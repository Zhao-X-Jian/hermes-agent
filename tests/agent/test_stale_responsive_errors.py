"""Real SDK status errors must not be masked by the no-response breaker (#89587)."""

import json
import time

import httpx
from openai import APIConnectionError, APIStatusError, OpenAI
import pytest

from agent import chat_completion_helpers as calls
from run_agent import AIAgent


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    import socket

    attempts = []

    def deny_connect(_socket, address):
        attempts.append(address)
        raise AssertionError(f"unexpected network connection: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", deny_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_connect)
    yield
    assert not attempts, f"unexpected network connections: {attempts!r}"


@pytest.fixture
def make_agent(monkeypatch):
    monkeypatch.setenv("HERMES_STREAM_STALE_GIVEUP", "3")
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "0")
    # Agent initialization must not resolve the dummy endpoint's live metadata.
    monkeypatch.setattr("agent.context_compressor.get_model_context_length",
                        lambda *_args, **_kwargs: 256_000)
    clients = []

    def build(handler):
        agent = AIAgent(
            api_key="test-only", base_url="https://example.com/v1", model="test-model",
            quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[],
        )
        agent._consecutive_stale_streams = 3
        agent._stale_circuit_opened_at = time.monotonic() - 120.0

        def client(**_kwargs):
            sdk = OpenAI(
                api_key="test-only", base_url="https://example.com/v1", max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            )
            clients.append(sdk)
            return sdk

        agent._create_request_openai_client = client
        return agent

    yield build
    for client in clients:
        client.close()


def _healthy_response(request):
    message = {"role": "assistant", "content": "recovered"}
    choice = {"index": 0, "finish_reason": "stop"}
    body = {"id": "test-response", "created": 0, "model": "test-model"}
    if json.loads(request.content).get("stream"):
        body.update(object="chat.completion.chunk", choices=[{**choice, "delta": message}])
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text=f"data: {json.dumps(body)}\n\ndata: [DONE]\n\n")
    body.update(object="chat.completion", choices=[{**choice, "message": message}])
    return httpx.Response(200, json=body)


@pytest.mark.parametrize("entry", [calls.direct_api_call, calls.interruptible_api_call,
                                    calls.interruptible_streaming_api_call])
@pytest.mark.parametrize("status", [401, 429, 503])
def test_status_error_closes_breaker_and_next_attempt_reaches_provider(make_agent, entry, status):
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(status, json={"error": {"message": "provider answered"}})
        return _healthy_response(request)

    agent = make_agent(handler)
    payload = {"model": "test-model", "messages": [{"role": "user", "content": "hello"}]}
    with pytest.raises(APIStatusError) as error:
        entry(agent, dict(payload))
    assert error.value.status_code == status
    assert len(requests) == 1
    assert agent._consecutive_stale_streams == 0
    assert agent._stale_circuit_opened_at is None
    response = entry(agent, dict(payload))
    assert response.choices[0].message.content == "recovered"
    assert len(requests) == 2


@pytest.mark.parametrize("entry", [calls.direct_api_call, calls.interruptible_api_call,
                                    calls.interruptible_streaming_api_call])
@pytest.mark.parametrize("transport_error", [httpx.ConnectError, httpx.ReadTimeout])
def test_no_response_keeps_breaker_open(make_agent, entry, transport_error):
    requests = []

    def handler(request):
        requests.append(request)
        raise transport_error("still unresponsive", request=request)

    agent = make_agent(handler)
    payload = {"model": "test-model", "messages": [{"role": "user", "content": "hello"}]}
    with pytest.raises(APIConnectionError):
        entry(agent, dict(payload))
    assert agent._consecutive_stale_streams == 3
    with pytest.raises(RuntimeError, match="consecutive stale attempts"):
        entry(agent, dict(payload))
    assert len(requests) == 1


@pytest.mark.parametrize("entry", [calls.interruptible_api_call,
                                    calls.interruptible_streaming_api_call])
def test_anthropic_status_error_preserves_original_error_and_allows_next_request(
    make_agent, entry, monkeypatch,
):
    anthropic = pytest.importorskip("anthropic")
    requests = []
    clients = []

    def handler(request):
        requests.append(request)
        return httpx.Response(429, json={
            "type": "error", "error": {"type": "rate_limit_error", "message": "provider answered"},
        })

    def client(**_kwargs):
        sdk = anthropic.Anthropic(
            api_key="test-only", base_url="https://example.com", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        clients.append(sdk)
        return sdk

    agent = make_agent(handler)
    agent.api_mode = "anthropic_messages"
    monkeypatch.setattr(agent, "_create_request_anthropic_client", client)
    payload = {"model": "test-model", "max_tokens": 16,
               "messages": [{"role": "user", "content": "hello"}]}
    try:
        for expected_requests in (1, 2):
            with pytest.raises(anthropic.APIStatusError) as error:
                entry(agent, dict(payload))
            assert error.value.status_code == 429
            assert len(requests) == expected_requests
            assert agent._consecutive_stale_streams == 0
            assert agent._stale_circuit_opened_at is None
    finally:
        for sdk in clients:
            sdk.close()


@pytest.mark.parametrize("entry", [calls.interruptible_api_call,
                                    calls.interruptible_streaming_api_call])
def test_bedrock_status_error_preserves_original_error_and_allows_next_request(
    make_agent, entry, monkeypatch,
):
    boto3 = pytest.importorskip("boto3")
    from botocore.exceptions import ClientError
    from botocore.stub import Stubber
    from agent import bedrock_adapter

    sdk = boto3.client(
        "bedrock-runtime", region_name="us-east-1",
        aws_access_key_id="test-only", aws_secret_access_key="test-only",
    )
    agent = make_agent(lambda request: pytest.fail("unexpected OpenAI dispatch"))
    agent.api_mode = "bedrock_converse"
    monkeypatch.setattr(bedrock_adapter, "_get_bedrock_runtime_client", lambda region: sdk)
    payload = {"modelId": "test-model", "messages": [
        {"role": "user", "content": [{"text": "hello"}]},
    ]}
    try:
        with Stubber(sdk) as stubber:
            operation = ("converse_stream" if entry is calls.interruptible_streaming_api_call
                         else "converse")
            for _ in range(2):
                stubber.add_client_error(
                    operation, service_error_code="ThrottlingException",
                    service_message="provider answered", http_status_code=429,
                    expected_params=payload,
                )
            for _ in range(2):
                with pytest.raises(ClientError) as error:
                    entry(agent, dict(payload))
                assert error.value.response["ResponseMetadata"]["HTTPStatusCode"] == 429
                assert agent._consecutive_stale_streams == 0
                assert agent._stale_circuit_opened_at is None
            stubber.assert_no_pending_responses()
    finally:
        sdk.close()


def test_inline_response_is_terminal_before_late_stale_watchdog(make_agent, monkeypatch):
    agent = make_agent(lambda request: httpx.Response(
        503, json={"error": {"message": "provider answered"}},
    ))
    reset = calls._reset_stale_streak
    late_stale_transitions = []

    def reset_then_fire_late_watchdog(current):
        reset(current)
        late_stale_transitions.append(current._active_request_abort("stale_call_kill"))

    monkeypatch.setattr(calls, "_reset_stale_streak", reset_then_fire_late_watchdog)
    with pytest.raises(APIStatusError) as error:
        calls.direct_api_call(agent, {
            "model": "test-model", "messages": [{"role": "user", "content": "hello"}],
        })
    assert error.value.status_code == 503
    assert late_stale_transitions == [False]
    assert agent._consecutive_stale_streams == 0
    assert agent._stale_circuit_opened_at is None
