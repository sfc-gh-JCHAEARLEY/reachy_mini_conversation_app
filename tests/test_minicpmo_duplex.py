"""Tests for the MiniCPM-o full-duplex handler, against an in-process fake worker."""

import json
import base64
import asyncio
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import websockets
import pytest_asyncio

import reachy_mini_conversation_app.minicpmo_duplex as mod
from reachy_mini_conversation_app.minicpmo_duplex import (
    MiniCPMODuplexHandler,
    worker_health_url,
)
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


class FakeWorker:
    """A minimal stand-in for MiniCPM-o-Demo's /ws/duplex endpoint."""

    def __init__(self) -> None:
        """Record every message the handler sends."""
        self.received: list[dict[str, Any]] = []
        self.sessions = 0
        self.connections: list[Any] = []
        self.got_chunk = asyncio.Event()

    async def handler(self, ws: Any) -> None:
        """Serve one duplex session: acknowledge prepare, collect chunks, honour stop."""
        self.sessions += 1
        self.connections.append(ws)
        try:
            async for raw in ws:
                msg = json.loads(raw)
                self.received.append(msg)
                if msg["type"] == "prepare":
                    await ws.send(json.dumps({"type": "prepared", "prompt_length": 1}))
                elif msg["type"] == "audio_chunk":
                    self.got_chunk.set()
                elif msg["type"] == "stop":
                    await ws.send(json.dumps({"type": "stopped"}))
                    return
        except websockets.ConnectionClosed:
            pass

    def of_type(self, kind: str) -> list[dict[str, Any]]:
        """Return received messages of one type, in order."""
        return [m for m in self.received if m["type"] == kind]


@pytest_asyncio.fixture
async def worker(monkeypatch: Any) -> Any:
    """Start a fake worker on a free port and stub out profile loading and health polling."""
    fake = FakeWorker()
    server = await websockets.serve(fake.handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    fake.url = f"ws://127.0.0.1:{port}/ws/duplex"

    async def _ready(self: MiniCPMODuplexHandler) -> None:
        return None

    monkeypatch.setattr(MiniCPMODuplexHandler, "_wait_for_worker", _ready)
    monkeypatch.setattr(mod, "get_session_instructions", lambda: "You are Reachy at the Snowflake booth.")
    monkeypatch.setattr(mod, "get_voice_sample_path", lambda: None)
    monkeypatch.setattr(mod, "RECONNECT_BACKOFF_S", (0.05,))
    yield fake
    server.close()
    await server.wait_closed()


def _build_handler(url: str, **cfg: Any) -> MiniCPMODuplexHandler:
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    deps.head_wobbler = MagicMock()
    deps.camera_worker = cfg.pop("camera_worker", None)
    handler = MiniCPMODuplexHandler(deps)
    handler.ws_url = url
    handler.send_video = cfg.get("send_video", True)
    handler.frame_interval_s = cfg.get("frame_interval_s", 1.0)
    handler.echo_gate = cfg.get("echo_gate", False)
    return handler


async def _start(handler: MiniCPMODuplexHandler) -> asyncio.Task[None]:
    task = asyncio.create_task(handler.start_up())
    await asyncio.wait_for(handler._connected_event.wait(), timeout=5)
    return task


async def _stop(handler: MiniCPMODuplexHandler, task: asyncio.Task[None]) -> None:
    await handler.shutdown()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def _decode_chunk(msg: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(msg["audio_base64"]), dtype=np.float32)


async def _until(predicate: Any, timeout: float = 3.0) -> None:
    async def _poll() -> None:
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(_poll(), timeout=timeout)


def test_health_url_from_ws_url() -> None:
    """The /health URL is derived from the duplex WebSocket URL."""
    assert worker_health_url("ws://127.0.0.1:22400/ws/duplex") == "http://127.0.0.1:22400/health"
    assert worker_health_url("wss://robot.local:8443/ws/duplex") == "https://robot.local:8443/health"


@pytest.mark.asyncio
async def test_prepare_sends_profile_instructions_and_voice_sample(worker: FakeWorker, monkeypatch: Any) -> None:
    """Prepare carries the profile instructions and the 16 kHz voice clone reference."""
    ref = np.linspace(-0.5, 0.5, 8000, dtype=np.float32)
    monkeypatch.setattr(mod, "get_voice_sample_path", lambda: "/profiles/booth/voice_sample.wav")
    monkeypatch.setattr(mod, "load_reference_audio", lambda path: ref)

    handler = _build_handler(worker.url)
    task = await _start(handler)
    prepare = worker.of_type("prepare")[0]
    await _stop(handler, task)

    assert prepare["system_prompt"] == "Streaming Duplex Conversation! You are Reachy at the Snowflake booth."
    assert prepare["max_slice_nums"] == 1
    sent_ref = np.frombuffer(base64.b64decode(prepare["ref_audio_base64"]), dtype=np.float32)
    np.testing.assert_array_equal(sent_ref, ref)


@pytest.mark.asyncio
@pytest.mark.parametrize("rate,stereo", [(16000, False), (24000, False), (48000, True)])
async def test_mic_audio_becomes_one_second_16k_mono_chunks(worker: FakeWorker, rate: int, stereo: bool) -> None:
    """Mic frames at any rate and layout become exact 1 s, 16 kHz mono float32 chunks."""
    handler = _build_handler(worker.url)
    task = await _start(handler)

    # 2.5 s of int16 audio in 20 ms frames, as LocalStream delivers it
    frame_len = rate // 50
    for i in range(125):
        frame = np.full(frame_len, 1000 + i, dtype=np.int16)
        if stereo:
            frame = np.stack([frame, np.zeros_like(frame)], axis=1)
        await handler.receive((rate, frame))
        await asyncio.sleep(0)
    await _until(lambda: len(worker.of_type("audio_chunk")) >= 2)
    await _stop(handler, task)

    chunks = worker.of_type("audio_chunk")
    assert len(chunks) == 2  # the trailing half second stays buffered
    for msg in chunks:
        audio = _decode_chunk(msg)
        assert audio.dtype == np.float32
        assert len(audio) == 16000
        assert np.abs(audio).max() > 0.02  # left channel kept, not the silent right one


@pytest.mark.asyncio
async def test_frames_attached_at_configured_interval(worker: FakeWorker) -> None:
    """Camera frames ride along as JPEGs no more often than the frame interval."""
    camera = MagicMock()
    camera.get_latest_frame.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
    handler = _build_handler(worker.url, camera_worker=camera, frame_interval_s=10.0)
    task = await _start(handler)

    second = np.zeros(16000, dtype=np.int16)
    for _ in range(3):
        await handler.receive((16000, second))
        await asyncio.sleep(0.02)
    await _until(lambda: len(worker.of_type("audio_chunk")) >= 3)
    await _stop(handler, task)

    chunks = worker.of_type("audio_chunk")
    with_frames = [m for m in chunks if m.get("frame_base64_list")]
    assert len(with_frames) == 1  # only the first chunk falls on a 10 s frame boundary
    jpeg = base64.b64decode(with_frames[0]["frame_base64_list"][0])
    assert jpeg[:2] == b"\xff\xd8"


@pytest.mark.asyncio
async def test_no_frames_when_video_disabled(worker: FakeWorker) -> None:
    """With video off, the camera is never read and chunks carry audio only."""
    camera = MagicMock()
    camera.get_latest_frame.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    handler = _build_handler(worker.url, camera_worker=camera, send_video=False)
    task = await _start(handler)
    await handler.receive((16000, np.zeros(16000, dtype=np.int16)))
    await asyncio.wait_for(worker.got_chunk.wait(), timeout=3)
    await _stop(handler, task)

    assert "frame_base64_list" not in worker.of_type("audio_chunk")[0]
    camera.get_latest_frame.assert_not_called()


@pytest.mark.asyncio
async def test_model_audio_is_queued_as_int16_24k_and_drives_wobble(worker: FakeWorker) -> None:
    """Model speech is queued as 24 kHz int16 and fed to the head wobbler."""
    handler = _build_handler(worker.url)
    task = await _start(handler)

    speech = np.full(2400, 0.25, dtype=np.float32)  # 100 ms
    await worker.connections[0].send(
        json.dumps({"type": "audio_only", "audio_data": base64.b64encode(speech.tobytes()).decode()})
    )
    rate, pcm = await asyncio.wait_for(handler.output_queue.get(), timeout=3)
    await _stop(handler, task)

    assert rate == 24000
    assert pcm.dtype == np.int16 and pcm.shape == (1, 2400)
    assert int(pcm[0, 0]) == int(0.25 * 32767)
    fed = handler.deps.head_wobbler.feed.call_args.args[0]
    np.testing.assert_array_equal(np.frombuffer(base64.b64decode(fed), dtype=np.int16), pcm.reshape(-1))


@pytest.mark.asyncio
async def test_turn_transcript_emitted_when_model_starts_listening(worker: FakeWorker) -> None:
    """A speaking turn's text, minus control tokens, is emitted once the model listens."""
    handler = _build_handler(worker.url)
    task = await _start(handler)
    ws = worker.connections[0]

    for text in ("Welcome to the ", "<|speak|>Snowflake booth!"):
        await ws.send(json.dumps({"type": "result", "is_listen": False, "text": text}))
    await ws.send(json.dumps({"type": "result", "is_listen": True, "text": ""}))

    out = await asyncio.wait_for(handler.output_queue.get(), timeout=3)
    await _stop(handler, task)

    assert out.args[0] == {"role": "assistant", "content": "Welcome to the Snowflake booth!"}


@pytest.mark.asyncio
async def test_model_finishing_with_speech_queued_keeps_playing(worker: FakeWorker) -> None:
    """The model often finishes generating before playback does; that backlog must play out."""
    handler = _build_handler(worker.url)
    handler._clear_queue = MagicMock()
    task = await _start(handler)
    ws = worker.connections[0]

    await ws.send(json.dumps({"type": "result", "is_listen": False, "text": "Let me tell you about"}))
    three_seconds = np.zeros(72000, dtype=np.float32)
    await ws.send(json.dumps({"type": "audio_only", "audio_data": base64.b64encode(three_seconds.tobytes()).decode()}))
    await ws.send(json.dumps({"type": "result", "is_listen": True}))
    await asyncio.wait_for(handler.output_queue.get(), timeout=3)  # the queued speech
    await asyncio.wait_for(handler.output_queue.get(), timeout=3)  # the turn transcript
    await _stop(handler, task)

    handler._clear_queue.assert_not_called()


@pytest.mark.asyncio
async def test_visitor_talking_over_reachy_interrupts_and_forces_listen(worker: FakeWorker) -> None:
    """Sustained mic voice during playback flushes speech, sends force_listen, then hands back the floor."""
    handler = _build_handler(worker.url)
    # Like LocalStream.clear_audio_queue: flush the player and swap in an empty queue
    handler._clear_queue = MagicMock(side_effect=lambda: setattr(handler, "output_queue", asyncio.Queue()))
    task = await _start(handler)
    ws = worker.connections[0]

    await ws.send(json.dumps({"type": "result", "is_listen": False, "text": "User groups meet"}))
    speech = np.zeros(72000, dtype=np.float32)
    await ws.send(json.dumps({"type": "audio_only", "audio_data": base64.b64encode(speech.tobytes()).decode()}))
    await _until(lambda: handler._robot_speaking())

    loud = np.full(320, 6000, dtype=np.int16)  # 20 ms frames, well above the default threshold
    for _ in range(50):  # 1 s of the visitor talking
        await handler.receive((16000, loud))
    await _until(lambda: worker.of_type("audio_chunk"))

    assert handler._clear_queue.called
    handler.deps.head_wobbler.reset.assert_called()
    assert worker.of_type("audio_chunk")[0].get("force_listen") is True

    # Speech still in flight from the interrupted answer is dropped
    await ws.send(json.dumps({"type": "audio_only", "audio_data": base64.b64encode(speech[:2400].tobytes()).decode()}))
    await asyncio.sleep(0.1)
    queued = [handler.output_queue.get_nowait() for _ in range(handler.output_queue.qsize())]
    assert not [q for q in queued if isinstance(q, tuple)]

    # After the visitor goes quiet, chunks stop forcing listen
    quiet = np.zeros(320, dtype=np.int16)
    for _ in range(100):  # 2 s of silence
        await handler.receive((16000, quiet))
    await _until(lambda: len(worker.of_type("audio_chunk")) >= 3)
    await _stop(handler, task)

    assert "force_listen" not in worker.of_type("audio_chunk")[-1]
    assert not handler._barge_in_active


@pytest.mark.asyncio
async def test_no_barge_in_when_reachy_is_silent(worker: FakeWorker) -> None:
    """A visitor talking while Reachy is quiet is ordinary input, not an interruption."""
    handler = _build_handler(worker.url)
    handler._clear_queue = MagicMock()
    task = await _start(handler)

    loud = np.full(320, 6000, dtype=np.int16)
    for _ in range(50):
        await handler.receive((16000, loud))
    await asyncio.wait_for(worker.got_chunk.wait(), timeout=3)
    await _stop(handler, task)

    handler._clear_queue.assert_not_called()
    assert "force_listen" not in worker.of_type("audio_chunk")[0]


@pytest.mark.asyncio
async def test_backchannel_listen_results_do_not_flush(worker: FakeWorker) -> None:
    """Listening results with little speech left do not cut playback."""
    handler = _build_handler(worker.url)
    handler._clear_queue = MagicMock()
    task = await _start(handler)
    ws = worker.connections[0]

    # Short answer that has nearly finished playing, then the model listens.
    await ws.send(json.dumps({"type": "result", "is_listen": False, "text": "Sure."}))
    short = np.zeros(4800, dtype=np.float32)  # 200 ms
    await ws.send(json.dumps({"type": "audio_only", "audio_data": base64.b64encode(short.tobytes()).decode()}))
    for _ in range(3):
        await ws.send(json.dumps({"type": "result", "is_listen": True}))
    await _until(lambda: handler._results_seen >= 4)
    await _stop(handler, task)

    handler._clear_queue.assert_not_called()


@pytest.mark.asyncio
async def test_reconnects_and_prepares_again_after_session_ends(worker: FakeWorker) -> None:
    """When the worker ends a session, the handler reconnects and prepares again."""
    handler = _build_handler(worker.url)
    task = await _start(handler)
    handler._connected_event.clear()

    await worker.connections[0].close()
    await asyncio.wait_for(handler._connected_event.wait(), timeout=5)
    await _stop(handler, task)

    assert worker.sessions == 2
    assert len(worker.of_type("prepare")) == 2


@pytest.mark.asyncio
async def test_echo_gate_sends_silence_while_robot_speaks(worker: FakeWorker) -> None:
    """With the echo gate on, mic audio is replaced by silence during robot speech."""
    handler = _build_handler(worker.url, echo_gate=True)
    handler.barge_in = False  # isolate the gate; barge-in deliberately opens it for a talking visitor
    task = await _start(handler)

    handler._playback_until = mod.time.monotonic() + 5.0  # robot mid-sentence
    await handler.receive((16000, np.full(16000, 8000, dtype=np.int16)))
    await asyncio.wait_for(worker.got_chunk.wait(), timeout=3)
    await _stop(handler, task)

    assert not _decode_chunk(worker.of_type("audio_chunk")[0]).any()


@pytest.mark.asyncio
async def test_observers_see_user_chunks_and_results(worker: FakeWorker) -> None:
    """Chunk and result observers receive what the handler sends and receives."""
    handler = _build_handler(worker.url)
    chunks: list[np.ndarray] = []
    results: list[dict[str, Any]] = []

    async def on_result(result: dict[str, Any]) -> None:
        results.append(result)

    handler.chunk_observers.append(chunks.append)
    handler.result_observers.append(on_result)
    task = await _start(handler)

    await handler.receive((16000, np.zeros(16000, dtype=np.int16)))
    await worker.connections[0].send(json.dumps({"type": "result", "is_listen": True, "wall_clock_ms": 420}))
    await _until(lambda: chunks and results)
    await _stop(handler, task)

    assert len(chunks[0]) == 16000
    assert results[0]["wall_clock_ms"] == 420


@pytest.mark.asyncio
async def test_apply_personality_restarts_session(worker: FakeWorker, monkeypatch: Any) -> None:
    """Changing personality restarts the session with a fresh prepare."""
    import reachy_mini_conversation_app.config as cfg_mod

    monkeypatch.setattr(cfg_mod, "set_custom_profile", lambda profile: None)
    handler = _build_handler(worker.url)
    task = await _start(handler)
    handler._connected_event.clear()

    status = await handler.apply_personality("snowflake_community")
    await asyncio.wait_for(handler._connected_event.wait(), timeout=5)
    await _stop(handler, task)

    assert "Restarting" in status
    assert len(worker.of_type("prepare")) == 2


def test_make_handler_selects_backend(monkeypatch: Any) -> None:
    """CONVERSATION_BACKEND selects the handler; unknown values are rejected."""
    from reachy_mini_conversation_app.main import make_handler
    from reachy_mini_conversation_app.config import config

    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())
    monkeypatch.setattr(config, "CONVERSATION_BACKEND", "minicpmo")
    assert isinstance(make_handler(deps), MiniCPMODuplexHandler)

    monkeypatch.setattr(config, "CONVERSATION_BACKEND", "nope")
    with pytest.raises(ValueError):
        make_handler(deps)
