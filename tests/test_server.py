"""Unit tests for the ModelFit MCP server (tools and STDIO JSON-RPC 2.0 loop)."""

import io
import json
import unittest
from unittest.mock import patch

from modelfit import __version__, server
from modelfit.ensemble import EnsemblePrediction
from modelfit.evaluator import BenchmarkResult
from modelfit.hardware import SystemSpecs


class TestMCPServer(unittest.TestCase):
    def setUp(self):
        self.mock_specs = SystemSpecs(
            os_name="Linux",
            cpu_count=8,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            has_cuda=False,
        )

    def test_tools_schema_completeness(self):
        names = [t["name"] for t in server.TOOLS]
        expected = [
            "get_hardware_specs",
            "search_compatible_models",
            "swap_active_model",
            "get_active_model_status",
            "get_integration_code",
            "recommend_and_scaffold",
            "benchmark_models",
            "find_ensemble_models",
            "ensemble_predict",
        ]
        self.assertEqual(names, expected)
        for tool in server.TOOLS:
            self.assertIn("description", tool)
            self.assertIn("inputSchema", tool)
            self.assertEqual(tool["inputSchema"].get("type"), "object")

    @patch.object(server, "detect_system_specs")
    def test_get_hardware_specs(self, mock_detect):
        mock_detect.return_value = self.mock_specs
        res = server.handle_tool_call("get_hardware_specs", {})
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["specs"]["ram_available_gb"], 8.0)

    @patch.object(server.hf_client, "search_models")
    @patch.object(server, "detect_system_specs")
    def test_search_compatible_models_respects_limit(self, mock_detect, mock_search):
        mock_detect.return_value = self.mock_specs
        mock_search.return_value = [
            {"id": f"org/model-{i}", "downloads": 100 - i, "likes": 10, "pipeline_tag": "image-classification", "tags": ["params:0.1B"]}
            for i in range(6)
        ]
        res = server.handle_tool_call("search_compatible_models", {"query": "plant", "limit": 2})
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["count"], 6)
        self.assertEqual(len(res["models"]), 2)

    @patch.object(server.gateway, "load_model")
    @patch.object(server, "detect_system_specs")
    def test_swap_active_model(self, mock_detect, mock_load):
        mock_detect.return_value = self.mock_specs
        mock_load.return_value = {"status": "loaded", "model_id": "org/small", "device": "cpu", "task": "image-classification"}

        missing = server.handle_tool_call("swap_active_model", {})
        self.assertEqual(missing["status"], "error")

        oom = server.handle_tool_call("swap_active_model", {"model_id": "org/huge", "params_billions": 70.0})
        self.assertEqual(oom["status"], "error")

        ok = server.handle_tool_call("swap_active_model", {"model_id": "org/small", "params_billions": 0.1})
        self.assertEqual(ok["status"], "success")
        self.assertEqual(ok["active_model"]["model_id"], "org/small")

    def test_get_active_model_status(self):
        server.gateway.active_model_id = "org/active"
        server.gateway.pipeline_tag = "image-classification"
        server.gateway.target_device = "cpu"
        res = server.handle_tool_call("get_active_model_status", {})
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["active_model"], "org/active")

    def test_get_integration_code(self):
        err = server.handle_tool_call("get_integration_code", {})
        self.assertEqual(err["status"], "error")

        res = server.handle_tool_call("get_integration_code", {"model_id": "org/demo", "pipeline_tag": "image-classification"})
        self.assertEqual(res["status"], "success")
        self.assertIn("org/demo", res["code"])

    @patch.object(server.hf_client, "search_models")
    @patch.object(server, "detect_system_specs")
    def test_recommend_and_scaffold(self, mock_detect, mock_search):
        mock_detect.return_value = self.mock_specs
        mock_search.return_value = []
        err = server.handle_tool_call("recommend_and_scaffold", {"query": "unknown"})
        self.assertEqual(err["status"], "error")

        mock_search.return_value = [
            {"id": "org/best", "downloads": 500, "likes": 25, "pipeline_tag": "image-classification", "tags": ["params:0.2B"]}
        ]
        res = server.handle_tool_call("recommend_and_scaffold", {"query": "plant"})
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["selected_model"]["model_id"], "org/best")
        self.assertIn("org/best", res["integration_code"])

    @patch.object(server.evaluator, "benchmark_models")
    def test_benchmark_models(self, mock_bench):
        mock_bench.return_value = [
            BenchmarkResult(
                model_id="org/fast",
                avg_latency_ms=12.5,
                avg_confidence=0.95,
                composite_score=0.94,
                samples_evaluated=1,
                predictions=[],
                rank=1,
            )
        ]
        res = server.handle_tool_call("benchmark_models", {"model_ids": ["org/fast"], "test_samples": ["leaf.jpg"]})
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["recommended_model"], "org/fast")
        self.assertEqual(res["evaluated_count"], 1)

    @patch.object(server.ensemble_gateway, "find_ensemble_candidates")
    def test_find_ensemble_models(self, mock_find):
        mock_find.return_value = [{"model_id": "org/m1"}, {"model_id": "org/m2"}]
        res = server.handle_tool_call("find_ensemble_models", {"query": "plant", "max_models": 2})
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["count"], 2)

    @patch.object(server.ensemble_gateway, "predict_ensemble")
    def test_ensemble_predict(self, mock_pred):
        err = server.handle_tool_call("ensemble_predict", {"model_ids": ["org/m1"]})
        self.assertEqual(err["status"], "error")

        mock_pred.return_value = [
            EnsemblePrediction(label="healthy", score=0.92, votes=2, participating_models=["org/m1", "org/m2"])
        ]
        res = server.handle_tool_call("ensemble_predict", {"model_ids": ["org/m1", "org/m2"], "input_data": "leaf.jpg"})
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["predictions"][0]["label"], "healthy")

    def test_unknown_tool(self):
        res = server.handle_tool_call("nonexistent_tool", {})
        self.assertEqual(res["status"], "error")

    @patch.object(server, "detect_system_specs")
    def test_stdio_jsonrpc_loop(self, mock_detect):
        mock_detect.return_value = self.mock_specs
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_hardware_specs", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 4, "method": "ping"},
            {"jsonrpc": "2.0", "id": 5, "method": "unknown/method"},
        ]
        stdin_data = "\n".join(json.dumps(r) for r in requests) + "\n"
        stdout_buf = io.StringIO()

        with patch("sys.stdin", io.StringIO(stdin_data)), patch("sys.stdout", stdout_buf):
            server.run_stdio_server()

        responses = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(responses), 5)  # notification produces no response
        self.assertEqual(responses[0]["result"]["serverInfo"]["version"], __version__)
        self.assertEqual(len(responses[1]["result"]["tools"]), 9)
        self.assertFalse(responses[2]["result"]["isError"])
        self.assertEqual(responses[3]["result"], {})
        self.assertEqual(responses[4]["error"]["code"], -32601)

    def test_hf_token_env_fallback(self):
        with patch.dict("os.environ", {"HF_TOKEN": "test_env_token"}):
            client = server.HFHardwareClient()
            self.assertEqual(client.token, "test_env_token")

    def test_search_compatible_models_schema_has_limit(self):
        search_tool = next(t for t in server.TOOLS if t["name"] == "search_compatible_models")
        self.assertIn("limit", search_tool["inputSchema"]["properties"])

    def test_search_compatible_models_invalid_limit(self):
        res = server.handle_tool_call("search_compatible_models", {"query": "plant", "limit": "abc"})
        self.assertEqual(res["status"], "error")

    @patch.object(server, "detect_system_specs")
    def test_tool_exception_returns_structured_error(self, mock_detect):
        mock_detect.side_effect = RuntimeError("boom")
        res = server.handle_tool_call("get_hardware_specs", None)
        self.assertEqual(res["status"], "error")
        self.assertIn("boom", res["message"])

    @patch.object(server, "detect_system_specs")
    def test_stdio_edge_cases(self, mock_detect):
        mock_detect.return_value = self.mock_specs
        lines = [
            "{not valid json",
            json.dumps([1, 2, 3]),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 9}}),
            json.dumps({"jsonrpc": "2.0", "method": "custom/notify"}),
            json.dumps({"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": None}),
            json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "get_hardware_specs", "arguments": None}}),
        ]
        stdin_data = "\n".join(lines) + "\n"
        stdout_buf = io.StringIO()

        with patch("sys.stdin", io.StringIO(stdin_data)), patch("sys.stdout", stdout_buf):
            server.run_stdio_server()

        responses = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(responses), 4)
        self.assertEqual(responses[0]["error"]["code"], -32700)
        self.assertEqual(responses[1]["error"]["code"], -32600)
        self.assertEqual(responses[2]["id"], 10)
        self.assertEqual(responses[3]["id"], 11)
        self.assertFalse(responses[3]["result"]["isError"])

    def test_stdio_internal_error_preserves_id(self):
        requests = [
            {"jsonrpc": "2.0", "id": 42, "method": "tools/call", "params": {"name": "get_hardware_specs"}},
        ]
        stdin_data = "\n".join(json.dumps(r) for r in requests) + "\n"
        stdout_buf = io.StringIO()

        with (
            patch("sys.stdin", io.StringIO(stdin_data)),
            patch("sys.stdout", stdout_buf),
            patch.object(server, "handle_tool_call", side_effect=RuntimeError("handler crash")),
        ):
            server.run_stdio_server()

        responses = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(responses), 1)
        self.assertEqual(responses[0]["id"], 42)
        self.assertEqual(responses[0]["error"]["code"], -32603)


if __name__ == "__main__":
    unittest.main()
