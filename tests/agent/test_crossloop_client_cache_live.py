"""Real overlapping HTTP requests protect live-loop auxiliary ownership (#137365)."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest

from agent import auxiliary_client as auxiliary


@pytest.fixture
def provider_server():
    received = {name: threading.Event() for name in ("a", "b")}
    release = {name: threading.Event() for name in ("a", "b")}
    failures = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            content = payload["messages"][0]["content"]
            name, phase = content.split(":")
            if phase == "held":
                received[name].set()
                if not release[name].wait(timeout=15):
                    failures.append(f"{name} was never released")
            body = json.dumps({
                "id": "local-response", "object": "chat.completion", "created": 0,
                "model": "test-model", "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": content}}],
            }).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # Cancelling the held request closes its connection.

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", received, release
    finally:
        for event in release.values():
            event.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert not failures


@pytest.mark.parametrize("cancel_first", [False, True])
def test_live_loops_keep_their_clients_and_cancellation_is_local(provider_server, cancel_first):
    base_url, received, release = provider_server
    clients, loops, tasks = {}, {}, {}
    with auxiliary._client_cache_lock:
        auxiliary._client_cache.clear()

    def cached_client():
        return auxiliary._get_cached_client(
            "custom", "test-model", async_mode=True, base_url=base_url, api_key="test-only",
        )[0]

    async def worker(name):
        loops[name] = asyncio.get_running_loop()
        tasks[name] = asyncio.current_task()
        client = cached_client()
        clients[name] = client

        async def request(phase):
            response = await client.chat.completions.create(
                model="test-model", messages=[{"role": "user", "content": f"{name}:{phase}"}],
                timeout=10,
            )
            return response.choices[0].message.content

        try:
            assert await request("warmup") == f"{name}:warmup"
            assert cached_client() is client
            try:
                content = await request("held")
            except asyncio.CancelledError:
                assert cancel_first and name == "a"
                assert not client.is_closed()
                content = await request("after-cancel")
            assert cached_client() is client
            return content
        finally:
            await client.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(lambda: asyncio.run(worker("a")))
        second = None
        try:
            assert received["a"].wait(timeout=10), "first request did not start"
            second = pool.submit(lambda: asyncio.run(worker("b")))
            assert received["b"].wait(timeout=10), "second request did not overlap"
            assert clients["a"] is not clients["b"]
            assert not clients["a"].is_closed(), "another live loop evicted the first client"
            assert not clients["b"].is_closed()
            if cancel_first:
                loops["a"].call_soon_threadsafe(tasks["a"].cancel)
                assert first.result(timeout=10) == "a:after-cancel"
                assert not clients["b"].is_closed(), "cancellation closed another loop's client"
            else:
                release["a"].set()
                assert first.result(timeout=10) == "a:held"
            release["b"].set()
            assert second.result(timeout=10) == "b:held"
        finally:
            for event in release.values():
                event.set()
            for loop, task in [(loops.get(name), tasks.get(name)) for name in ("a", "b")]:
                if loop is not None and not loop.is_closed() and task is not None:
                    loop.call_soon_threadsafe(task.cancel)
    assert all(loop.is_closed() for loop in loops.values())
    assert all(client.is_closed() for client in clients.values())
    auxiliary.cleanup_stale_async_clients()
    with auxiliary._client_cache_lock:
        assert not auxiliary._client_cache
