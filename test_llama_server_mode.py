"""llama-server integration: health caching, cancellation, fallback policy, JSON grammar."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import PropertyMock, patch

from models.llm import LlamaCPP
from pipeline.errors import PipelineCancelledError


class FakeLlamaServer:
    def __init__(self):
        self.health_hits = 0
        self.health_status = 200
        self.bodies = []
        self.chunks = ["Once ", "upon ", "a time."]
        self.reject_response_format = False
        self.abort_after_first_chunk = False
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                fake.health_hits += 1
                body = json.dumps({"status": "ok" if fake.health_status == 200 else "loading"}).encode()
                self.send_response(fake.health_status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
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


if __name__ == "__main__":
    unittest.main()
