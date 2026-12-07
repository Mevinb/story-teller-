"""llama-server integration: health caching, cancellation, fallback policy, JSON grammar."""
import json
import threading
import tempfile
from pathlib import Path
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import PropertyMock, patch

from models.llm import LlamaCPP, LocalModelNotReadyError, list_gguf_models
from pipeline.errors import PipelineCancelledError


class FakeLlamaServer:
    def __init__(self):
        self.health_hits = 0
        self.health_status = 200
        self.bodies = []
        self.chunks = ["Once ", "upon ", "a time."]
        self.reject_response_format = False
        self.abort_after_first_chunk = False
        self.router_models = None
        self.load_requests = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                fake.health_hits += 1
                if fake.router_models is not None and self.path == "/props":
                    data = {"role": "router"}
                elif fake.router_models is not None and self.path == "/models":
                    data = {"data": fake.router_models}
                else:
                    data = {"status": "ok" if fake.health_status == 200 else "loading"}
                body = json.dumps(data).encode()
                self.send_response(fake.health_status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/models/load":
                    fake.load_requests.append(body)
                    fake.router_models[0]["status"]["value"] = "loaded"
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"success":true}')
                    return
                fake.bodies.append(body)
                if fake.reject_response_format and "response_format" in body:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"error":"bad response_format"}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for i, text in enumerate(fake.chunks):
                    self._event({"choices": [{"delta": {"content": text}, "finish_reason": None}]})
                    if fake.abort_after_first_chunk:
                        return
                self._event({"choices": [{"delta": {}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 7, "completion_tokens": 3}})
                self.wfile.write(b"data: [DONE]\n\n")

            def _event(self, payload):
                self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
                self.wfile.flush()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class LlamaServerModeTests(unittest.TestCase):
    def setUp(self):
        LlamaCPP._SERVER_HEALTH.clear()
        self.server = FakeLlamaServer()
        self.addCleanup(self.server.stop)
        self.model = LlamaCPP(model_path="test.gguf", server_url=self.server.url)
        # Any touch of the in-process engine is a failure unless a test opts in.
        llm_patch = patch.object(LlamaCPP, "llm", new_callable=PropertyMock,
                                 side_effect=AssertionError("in-process model must not load"))
        self.llm_mock = llm_patch.start()
        self.addCleanup(llm_patch.stop)

    def test_health_probe_is_cached(self):
        self.assertTrue(self.model.is_server_available())
        self.assertTrue(LlamaCPP(model_path="x.gguf", server_url=self.server.url).is_server_available())
        self.assertEqual(self.server.health_hits, 1)
        self.model.is_server_available(refresh=True)
        self.assertEqual(self.server.health_hits, 2)

    def test_loading_server_counts_as_available(self):
        self.server.health_status = 503
        self.assertTrue(self.model.is_server_available())

    def test_generate_collects_stream_and_usage(self):
        result = self.model.generate("Tell a story")
        self.assertEqual(result.content, "Once upon a time.")
        self.assertEqual(result.usage, {"prompt_tokens": 7, "completion_tokens": 3})
        self.assertTrue(self.server.bodies[0]["stream"])
        self.assertNotIn("response_format", self.server.bodies[0])

    def test_streaming_yields_chunks(self):
        self.assertEqual(list(self.model.generate_streaming("hi")), self.server.chunks)

    def test_real_schema_is_sent_as_grammar(self):
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
        self.model.generate("json please", schema=schema)
        self.assertEqual(self.server.bodies[0]["response_format"], {"type": "json_object", "schema": schema})

    def test_example_object_schema_only_forces_json(self):
        self.model.generate("json please", schema={"title": "Story title"})
        self.assertEqual(self.server.bodies[0]["response_format"], {"type": "json_object"})

    def test_rejected_response_format_retries_without_it(self):
        self.server.reject_response_format = True
        result = self.model.generate("json please", schema={"type": "object"})
        self.assertEqual(result.content, "Once upon a time.")
        self.assertEqual(len(self.server.bodies), 2)
        self.assertNotIn("response_format", self.server.bodies[1])

    def test_cancellation_propagates_without_fallback(self):
        seen = []
        self.model._should_cancel = lambda: bool(seen)
        with self.assertRaises(PipelineCancelledError):
            for chunk in self.model.generate_streaming("hi"):
                seen.append(chunk)
        self.assertEqual(seen, ["Once "])
        self.llm_mock.assert_not_called()

    def test_mid_stream_failure_raises_without_duplicate_text(self):
        self.server.abort_after_first_chunk = True
        seen = []
        with self.assertRaises(RuntimeError):
            for chunk in self.model.generate_streaming("hi"):
                seen.append(chunk)
        self.assertEqual(seen, ["Once "])
        self.llm_mock.assert_not_called()

    def test_unreachable_server_falls_back_in_process(self):
        self.assertTrue(self.model.is_server_available())  # cached as up
        self.server.stop()
        calls = []

        def fake_llm(**kwargs):
            calls.append(kwargs)
            return {"choices": [{"text": "local text"}], "usage": {}}

        self.llm_mock.side_effect = None
        self.llm_mock.return_value = fake_llm
        with patch.object(LlamaCPP, "inference_lock", new_callable=PropertyMock,
                          return_value=threading.Lock()):
            result = self.model.generate("hi")
        self.assertEqual(result.content, "local text")
        self.assertEqual(len(calls), 1)
        self.assertFalse(self.model.is_server_available())

    def test_name_is_stable_across_modes(self):
        name = self.model.get_name()
        LlamaCPP._SERVER_HEALTH.clear()
        self.server.health_status = 500
        self.assertEqual(LlamaCPP(model_path="test.gguf", server_url=self.server.url).get_name(), name)

    def test_router_missing_weights_fails_before_dispatching_inference(self):
        self.server.router_models = [{"id": self.model.model.removesuffix(".gguf"), "source": "preset",
                                      "status": {"value": "loading", "args": ["llama-server", "--alias", "test"]}}]
        with self.assertRaisesRegex(LocalModelNotReadyError, "Local model weights are missing"):
            self.model.prepare_for_generation()
        self.assertEqual(self.server.bodies, [])
        self.assertEqual(self.server.load_requests, [])
        self.llm_mock.assert_not_called()

    def test_router_preparation_loads_asynchronously_and_reports_readiness(self):
        self.server.router_models = [{"id": self.model.model.removesuffix(".gguf"), "source": "preset",
                                      "status": {"value": "unloaded", "args": ["llama-server", "--model", "/server/model.gguf"]}}]
        reports = []
        self.model.prepare_for_generation(on_status=lambda phase, message, **details: reports.append((phase, details)))
        self.assertEqual(self.server.load_requests, [{"model": self.model.model.removesuffix(".gguf")}])
        self.assertIn("waiting_for_model", [phase for phase, _ in reports])
        self.assertEqual(reports[-1][0], "model_ready")
        self.assertEqual(self.server.bodies, [])

    def test_stop_interrupts_router_loading_before_inference(self):
        self.server.router_models = [{"id": self.model.model.removesuffix(".gguf"), "source": "preset",
                                      "status": {"value": "loading", "args": ["llama-server", "--model", "/server/model.gguf"]}}]
        stop = threading.Event()

        def on_status(phase, message, **details):
            if phase == "waiting_for_model":
                stop.set()

        with self.assertRaises(PipelineCancelledError):
            self.model.prepare_for_generation(on_status=on_status, should_cancel=stop.is_set)
        self.assertEqual(self.server.bodies, [])
        self.llm_mock.assert_not_called()

    def test_router_loading_timeout_is_actionable_without_fallback(self):
        self.server.router_models = [{"id": self.model.model.removesuffix(".gguf"), "source": "preset",
                                      "status": {"value": "loading", "args": ["llama-server", "--model", "/server/model.gguf"]}}]
        self.model._SERVER_LOAD_WAIT = 0
        with self.assertRaisesRegex(LocalModelNotReadyError, "still loading"):
            self.model.prepare_for_generation()
        self.llm_mock.assert_not_called()

    def test_server_read_timeout_does_not_start_a_second_model(self):
        with patch("models.llm.urllib.request.urlopen", side_effect=TimeoutError("no response")):
            with self.assertRaisesRegex(LocalModelNotReadyError, "server timeout"):
                self.model._open_server_stream({"messages": []})
        self.llm_mock.assert_not_called()

    def test_model_inventory_omits_broken_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "valid.gguf").write_bytes(b"weight fixture")
            (root / "missing.gguf").symlink_to(root / "absent.gguf")
            with patch("models.llm._model_scan_dirs", return_value=[directory]), \
                    patch("models.llm.config.LLAMA_MODELS_DIR", directory), \
                    patch("models.llm.config.LLAMA_MODEL_PATH", str(root / "missing.gguf")):
                self.assertEqual(list_gguf_models(), ["valid.gguf"])


if __name__ == "__main__":
    unittest.main()
