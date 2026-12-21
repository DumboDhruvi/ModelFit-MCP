"""Unit tests for the local micro-API server."""

import io
import json
import unittest
from unittest.mock import patch, MagicMock
from modelfit import local_api
from modelfit.local_api import GatewayRequestHandler
from modelfit.adapter import ModelGateway, Prediction


class MockServer:
    pass


class TestLocalAPI(unittest.TestCase):
    def setUp(self):
        self.gateway = ModelGateway.get_instance()
        self.gateway.pipeline = MagicMock()

    def _create_handler(self, method: str, path: str, body: dict = None):
        request = MagicMock()
        client_address = ("127.0.0.1", 12345)
        server = MockServer()

        handler = GatewayRequestHandler.__new__(GatewayRequestHandler)
        handler.command = method
        handler.path = path
        handler.request = request
        handler.client_address = client_address
        handler.server = server
        handler.headers = {}
        handler.wfile = io.BytesIO()

        if body is not None:
            body_bytes = json.dumps(body).encode("utf-8")
            handler.rfile = io.BytesIO(body_bytes)
            handler.headers["Content-Length"] = str(len(body_bytes))
        else:
            handler.rfile = io.BytesIO(b"")

        handler.send_response = MagicMock()
        handler.send_header = MagicMock()
        handler.end_headers = MagicMock()

        return handler

    def test_get_status(self):
        self.gateway.active_model_id = "test-model"
        self.gateway.pipeline_tag = "image-classification"
        self.gateway.target_device = "cpu"

        handler = self._create_handler("GET", "/status")
        handler.do_GET()

        output = json.loads(handler.wfile.getvalue().decode("utf-8"))
        self.assertEqual(output["active_model"], "test-model")
        self.assertEqual(output["task"], "image-classification")

    @patch.object(local_api.gateway, "predict")
    def test_post_predict(self, mock_predict):
        mock_predict.return_value = [Prediction(label="healthy", score=0.99)]

        handler = self._create_handler("POST", "/predict", {"input": "leaf.jpg"})
        handler.do_POST()

        output = json.loads(handler.wfile.getvalue().decode("utf-8"))
        self.assertIn("predictions", output)
        self.assertEqual(output["predictions"][0]["label"], "healthy")

    def test_post_invalid_json_returns_400(self):
        handler = self._create_handler("POST", "/predict")
        raw = b"{not-valid-json"
        handler.rfile = io.BytesIO(raw)
        handler.headers["Content-Length"] = str(len(raw))
        handler.do_POST()

        handler.send_response.assert_called_with(400)
        output = json.loads(handler.wfile.getvalue().decode("utf-8"))
        self.assertIn("error", output)

    def test_post_missing_input_returns_400(self):
        handler = self._create_handler("POST", "/predict", {})
        handler.do_POST()
        handler.send_response.assert_called_with(400)

    @patch.object(local_api.gateway, "load_model")
    def test_post_swap_and_missing_model_id(self, mock_load):
        handler_err = self._create_handler("POST", "/swap", {})
        handler_err.do_POST()
        handler_err.send_response.assert_called_with(400)

        mock_load.return_value = {"status": "loaded", "model_id": "org/new", "device": "cpu", "task": "image-classification"}
        handler_ok = self._create_handler("POST", "/swap", {"model_id": "org/new", "task": "image-classification"})
        handler_ok.do_POST()
        handler_ok.send_response.assert_called_with(200)
        output = json.loads(handler_ok.wfile.getvalue().decode("utf-8"))
        self.assertEqual(output["model_id"], "org/new")

    def test_options_cors_preflight(self):
        handler = self._create_handler("OPTIONS", "/predict")
        handler.do_OPTIONS()
        handler.send_response.assert_called_with(204)

    def test_not_found_routes(self):
        get_handler = self._create_handler("GET", "/unknown")
        get_handler.do_GET()
        get_handler.send_response.assert_called_with(404)

        post_handler = self._create_handler("POST", "/unknown", {})
        post_handler.do_POST()
        post_handler.send_response.assert_called_with(404)


if __name__ == "__main__":
    unittest.main()
