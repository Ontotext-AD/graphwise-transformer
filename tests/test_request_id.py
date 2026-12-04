import contextvars
import io
import logging
import queue
import threading
import uuid

import grpc
import pytest

from graphwise_transformer import model as model_mod
from graphwise_transformer.model import EmbeddingModel, EmbeddingType, _WorkItem
from graphwise_transformer.proto import transformer_pb2 as pb
from graphwise_transformer.proto import transformer_pb2_grpc as pbg
from graphwise_transformer.request_context import (
    RequestIdFilter,
    configure_logging,
    join_request_ids,
    log_handler,
    normalize_request_id,
    request_id_var,
)
from graphwise_transformer.server import InferenceService, _build_server
from tests.test_server import _FakeRegistry


@pytest.fixture(autouse=True)
def _request_id_on_captured_records(caplog):
    request_id_filter = RequestIdFilter()
    caplog.handler.addFilter(request_id_filter)
    yield
    caplog.handler.removeFilter(request_id_filter)


def _is_uuid4(value: str) -> bool:
    return uuid.UUID(value).version == 4 and str(uuid.UUID(value)) == value


# ----------------------------
# Request IDs
# ----------------------------


@pytest.mark.parametrize("value", ["abc-123", "0b1f6d3c-5f3e-4a7e-9d0c-2f1d8f7a6b5c", "trace:span.1_x"])
def test_valid_request_id_is_kept(value):
    assert normalize_request_id(value) == value
    assert normalize_request_id(f"  {value} ".encode()) == value


@pytest.mark.parametrize("value", [None, "", "   ", "a\nINFO forged line", "x" * 129, "id with spaces"])
def test_missing_or_unsafe_request_id_is_replaced_with_uuid4(value):
    assert _is_uuid4(normalize_request_id(value))


def test_join_request_ids_deduplicates_and_caps():
    assert join_request_ids([]) == "-"
    assert join_request_ids(["b", "a", "b"]) == "b,a"
    ids = [f"r{i}" for i in range(10)]
    assert join_request_ids(ids) == ",".join(ids[:8]) + ",+2 more"


# ----------------------------
# Log format
# ----------------------------


def test_log_line_has_iso_utc_timestamp_and_request_id():
    stream = io.StringIO()
    handler = log_handler(stream)
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", None, None)
    record.created, record.msecs = 0.0, 0.0

    contextvars.copy_context().run(lambda: (request_id_var.set("req-1"), handler.handle(record)))
    handler.handle(record)  # outside a request

    assert stream.getvalue().splitlines() == [
        "1970-01-01T00:00:00.000Z INFO [req-1] test: hello",
        "1970-01-01T00:00:00.000Z INFO [-] test: hello",
    ]


def test_configure_logging_replaces_root_handlers():
    root, hf = logging.getLogger(), logging.getLogger("huggingface_hub")
    saved = root.handlers[:], root.level, hf.propagate
    try:
        root.handlers = []  # force=True would close pytest's handlers
        configure_logging(logging.DEBUG)
        assert len(root.handlers) == 1
        assert root.level == logging.DEBUG
        assert hf.propagate is False  # it writes with its own handler
    finally:
        root.handlers[:], hf.propagate = saved[0], saved[2]
        root.setLevel(saved[1])


# ----------------------------
# Server
# ----------------------------


@pytest.fixture
def stub():
    server = _build_server(2)
    pbg.add_InferenceServiceServicer_to_server(InferenceService(_FakeRegistry()), server)
    port = server.add_insecure_port("localhost:0")
    server.start()
    channel = grpc.insecure_channel(f"localhost:{port}")
    yield pbg.InferenceServiceStub(channel)
    channel.close()
    server.stop(None)


def _request_ids(caplog, prefix):
    return [r.request_id for r in caplog.records if r.getMessage().startswith(prefix)]


def test_request_id_is_logged_and_echoed(stub, caplog):
    with caplog.at_level(logging.INFO):
        _response, call = stub.EmbedSentence.with_call(
            pb.SentenceRequest(model_name="model", texts=["a"]),
            metadata=(("x-request-id", "req-42"),),
        )
    assert ("x-request-id", "req-42") in call.trailing_metadata()
    assert _request_ids(caplog, "EmbedSentence") == ["req-42"]


def test_missing_request_id_is_generated_and_echoed(stub, caplog):
    with caplog.at_level(logging.INFO):
        _response, call = stub.EmbedTokens.with_call(pb.TokenRequest(model_name="model", texts=["a"]))
    echoed = dict(call.trailing_metadata())["x-request-id"]
    assert _is_uuid4(echoed)
    assert _request_ids(caplog, "EmbedTokens") == [echoed]


def test_request_id_is_echoed_on_errors(stub):
    with pytest.raises(grpc.RpcError) as err:
        stub.EmbedSentence(
            pb.SentenceRequest(model_name="missing", texts=["a"]),
            metadata=(("x-request-id", "missing-1"),),
        )
    assert err.value.code() == grpc.StatusCode.NOT_FOUND
    assert ("x-request-id", "missing-1") in err.value.trailing_metadata()


def test_request_id_does_not_leak_between_calls(stub, caplog):
    with caplog.at_level(logging.INFO):
        for rid in ("first", "second", "third"):
            stub.EmbedSentence(
                pb.SentenceRequest(model_name="model", texts=["a"]),
                metadata=(("x-request-id", rid),),
            )
    assert _request_ids(caplog, "EmbedSentence") == ["first", "second", "third"]


# ----------------------------
# Model workers
# ----------------------------


class _CapturingFullQueue:
    def __init__(self):
        self.items = []

    def put(self, item, timeout=None):
        self.items.append(item)
        raise queue.Full


def test_embed_passes_the_request_id_to_the_worker():
    pool = object.__new__(EmbeddingModel)
    pool._closed = False
    pool._pending, pool._pending_lock = {}, threading.Lock()
    pool._input_queue = _CapturingFullQueue()
    pool._request_timeout_seconds = 0.01

    def embed():
        request_id_var.set("req-7")
        with pytest.raises(RuntimeError, match="queue is full"):
            pool.embed(EmbeddingType.SENTENCE, texts=["a"])

    contextvars.copy_context().run(embed)
    assert [item.trace_id for item in pool._input_queue.items] == ["req-7"]


class _FailingModel:
    def encode(self, *args, **kwargs):
        raise RuntimeError("boom")


def test_worker_failure_log_names_the_requests_in_the_batch(monkeypatch, caplog):
    monkeypatch.setattr(model_mod, "configure_logging", lambda level: None)
    monkeypatch.setattr(
        model_mod, "_load_sentence_transformer", lambda *a, **k: (_FailingModel(), "fp32", "sdpa")
    )
    monkeypatch.setattr(model_mod, "_tokenize_batch", lambda m, texts: [[1, 2] for _ in texts])
    input_queue, result_queue, ready_queue = queue.Queue(), queue.Queue(), queue.Queue()
    for rid, trace_id in (("r1", "a"), ("r2", "b")):
        input_queue.put(_WorkItem(rid, EmbeddingType.SENTENCE.value, ("x",), None, trace_id))
    input_queue.put(None)

    # In a copy of the context, as the worker sets the request ID and runs here.
    contextvars.copy_context().run(
        model_mod._worker_main,
        "fake", "cpu", "auto", False, 16384, 1000.0, input_queue, result_queue, ready_queue,
    )

    failures = [r for r in caplog.records if r.getMessage().startswith("Inference failed")]
    assert [r.request_id for r in failures] == ["a,b"]
    assert request_id_var.get() == "-"
