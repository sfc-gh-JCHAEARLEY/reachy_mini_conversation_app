"""Full-duplex conversation handler backed by a local MiniCPM-o 4.5 worker.

The model runs in OpenBMB's MiniCPM-o-Demo worker (``worker.py`` with the C++
``llama-omni-server`` backend). This handler speaks the worker's ``/ws/duplex``
protocol:

  client -> {"type": "prepare", "system_prompt", "ref_audio_base64", "max_slice_nums"}
  server -> {"type": "prepared"}
  client -> {"type": "audio_chunk", "audio_base64", "frame_base64_list"}   once per second
  server -> {"type": "result", "is_listen", "text", "wall_clock_ms", "kv_cache_length", ...}
  server -> {"type": "audio_only", "audio_data"}                           24 kHz float32 PCM
  client -> {"type": "stop"}

Audio in is 1 s of 16 kHz mono float32 per chunk; the worker drops stale chunks
when it falls behind. The worker restarts its C++ server after every session,
so a new session is only accepted once ``/health`` reports ``idle`` again.

Unlike the OpenAI handler there is no server VAD: the model decides when to
speak and when to yield (``is_listen``). The one exception is barge-in: the
model generates speech faster than real time, so seconds of it can be queued
on the robot when a visitor talks over it. When sustained voice is heard on
the mic during playback, the handler drops the queued speech and sends
``force_listen`` until the visitor stops, so the model hears the whole
interruption instead of finishing its old answer.

Tools are not exposed to the model; observers on user chunks and results are
the seam for a tool sidecar.
"""

import re
import json
import time
import base64
import asyncio
import logging
from typing import Any, Tuple, Callable, Optional, Awaitable

import cv2
import httpx
import numpy as np
import websockets
from fastrtc import AdditionalOutputs, AsyncStreamHandler, wait_for_item, audio_to_float32
from numpy.typing import NDArray
from scipy.signal import resample

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.prompts import get_voice_sample_path, get_session_instructions
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


logger = logging.getLogger(__name__)

MINICPMO_INPUT_SAMPLE_RATE = 16000
MINICPMO_OUTPUT_SAMPLE_RATE = 24000
CHUNK_SECONDS = 1.0

# Barge-in: this much continuous voice on the mic while Reachy is speaking interrupts it,
# and this much quiet afterwards hands the floor back to the model.
BARGE_IN_TRIGGER_S = 0.3
BARGE_IN_RELEASE_S = 0.8
# Short gaps inside a word or between words do not reset the voiced run.
BARGE_IN_GAP_S = 0.25
# Keep the echo gate closed a little after playback ends (speaker/room tail).
ECHO_GATE_TAIL_S = 0.3
# Longest side of camera frames sent to the model.
FRAME_MAX_SIDE = 640

# Control tokens that may leak into result text (e.g. <|speak|>, <|listen|>).
SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]*\|>")
# Every built-in MiniCPM-o duplex system prompt starts with this cue; keep it ahead of profile instructions.
DUPLEX_PROMPT_PREFIX = "Streaming Duplex Conversation!"

PREPARE_TIMEOUT_S = 120.0
WORKER_READY_TIMEOUT_S = 300.0
RECONNECT_BACKOFF_S = (1.0, 2.0, 5.0, 10.0)

ChunkObserver = Callable[[NDArray[np.float32]], Optional[Awaitable[None]]]
ResultObserver = Callable[[dict[str, Any]], Optional[Awaitable[None]]]


def worker_health_url(ws_url: str) -> str:
    """Derive the worker's HTTP /health URL from its duplex WebSocket URL."""
    base = ws_url.split("/ws/", 1)[0]
    if base.startswith("wss://"):
        base = "https://" + base[len("wss://"):]
    elif base.startswith("ws://"):
        base = "http://" + base[len("ws://"):]
    return base.rstrip("/") + "/health"


def to_mono_float32(audio: NDArray[Any]) -> NDArray[np.float32]:
    """Convert a mic frame (any dtype, mono or multi-channel) to mono float32."""
    if audio.ndim == 2:
        # Scipy channels-last convention
        if audio.shape[1] > audio.shape[0]:
            audio = audio.T
        if audio.shape[1] > 1:
            audio = audio[:, 0]
    return audio_to_float32(audio.reshape(-1)).astype(np.float32, copy=False)


def load_reference_audio(path: str) -> NDArray[np.float32]:
    """Load a voice sample as 16 kHz mono float32 for MiniCPM-o voice cloning."""
    import soundfile as sf

    data, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = np.asarray(data[:, 0], dtype=np.float32)
    if rate != MINICPMO_INPUT_SAMPLE_RATE:
        mono = np.asarray(resample(mono, int(len(mono) * MINICPMO_INPUT_SAMPLE_RATE / rate)), dtype=np.float32)
    return mono


def encode_frame(frame_bgr: NDArray[np.uint8]) -> str | None:
    """JPEG-encode a BGR camera frame, downscaled so its longest side is FRAME_MAX_SIDE."""
    h, w = frame_bgr.shape[:2]
    scale = FRAME_MAX_SIDE / max(h, w)
    image: NDArray[Any] = frame_bgr
    if scale < 1.0:
        image = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return None
    return base64.b64encode(jpeg.tobytes()).decode("ascii")


async def _notify(observers: list[Any], value: Any) -> None:
    """Call observers, awaiting coroutine results; one failing observer never stops the rest."""
    for observer in list(observers):
        try:
            result = observer(value)
            if asyncio.iscoroutine(result):
                await result
        except Exception as e:
            logger.warning("Observer %r failed: %s", observer, e)


class MiniCPMODuplexHandler(AsyncStreamHandler):
    """A full-duplex MiniCPM-o handler for fastrtc Stream and LocalStream."""

    def __init__(self, deps: ToolDependencies, gradio_mode: bool = False, instance_path: Optional[str] = None):
        """Initialize the handler."""
        super().__init__(
            expected_layout="mono",
            output_sample_rate=MINICPMO_OUTPUT_SAMPLE_RATE,
            input_sample_rate=MINICPMO_INPUT_SAMPLE_RATE,
        )

        self.deps = deps
        self.gradio_mode = gradio_mode
        self.instance_path = instance_path

        self.ws_url = config.MINICPMO_WORKER_URL
        self.send_video = config.MINICPMO_SEND_VIDEO
        self.frame_interval_s = config.MINICPMO_FRAME_INTERVAL_S
        self.echo_gate = config.MINICPMO_ECHO_GATE == "gate"
        self.barge_in = config.MINICPMO_BARGE_IN
        self.barge_in_rms = config.MINICPMO_BARGE_IN_RMS

        self.output_queue: "asyncio.Queue[Tuple[int, NDArray[np.int16]] | AdditionalOutputs]" = asyncio.Queue()
        # Newest two 1 s chunks; older ones are dropped like the worker does.
        self._send_queue: "asyncio.Queue[NDArray[np.float32]]" = asyncio.Queue(maxsize=2)

        self.connection: Any = None
        self._connected_event = asyncio.Event()
        self._stopping = False
        self._restart_requested = False

        # Mic accumulation at the incoming rate; resampled once per full second.
        self._in_rate: int | None = None
        self._in_buffer: list[NDArray[np.float32]] = []
        self._in_buffered = 0

        # Conversation state from the model's results
        self._speaking = False
        self._turn_text: list[str] = []
        self._playback_until = 0.0  # monotonic time when queued robot speech should finish
        self._last_frame_time = 0.0

        # Barge-in state, driven by mic energy per incoming frame
        self._voiced_s = 0.0
        self._quiet_s = 0.0
        self._barge_in_active = False
        self._suppress_audio = False  # drop speech still in flight from the interrupted turn

        self.last_activity_time = time.monotonic()
        self._results_seen = 0
        self._wall_ms_window: list[float] = []

        # Seams for a tool sidecar (speech-to-text, router): called with each
        # 1 s user chunk sent to the model and each result the model returns.
        self.chunk_observers: list[ChunkObserver] = []
        self.result_observers: list[ResultObserver] = []

        logger.info(
            "MiniCPM-o duplex handler: worker=%s video=%s frame_interval=%.1fs echo_gate=%s barge_in=%s. "
            "Tools are not available to the model in this mode.",
            self.ws_url, self.send_video, self.frame_interval_s, self.echo_gate, self.barge_in,
        )

    def copy(self) -> "MiniCPMODuplexHandler":
        """Create a copy of the handler."""
        return MiniCPMODuplexHandler(self.deps, self.gradio_mode, self.instance_path)

    # ── session lifecycle ────────────────────────────────────────────────────

    async def start_up(self) -> None:
        """Run duplex sessions until shutdown, reconnecting when one ends."""
        attempt = 0
        while not self._stopping:
            started = time.monotonic()
            try:
                await self._wait_for_worker()
                await self._run_session()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning("MiniCPM-o session ended with error: %s", e)
            finally:
                self.connection = None
                self._connected_event.clear()
                self._end_turn()

            if self._stopping:
                break
            if self._restart_requested:
                self._restart_requested = False
                attempt = 0
                continue
            # A session that ran for a while is not a failure; start backoff over.
            if time.monotonic() - started > 60:
                attempt = 0
            delay = RECONNECT_BACKOFF_S[min(attempt, len(RECONNECT_BACKOFF_S) - 1)]
            attempt += 1
            logger.info("Reconnecting to MiniCPM-o worker in %.0fs", delay)
            await asyncio.sleep(delay)

    async def _wait_for_worker(self) -> None:
        """Block until the worker reports the model loaded and idle (it reinitialises after each session)."""
        url = worker_health_url(self.ws_url)
        deadline = time.monotonic() + WORKER_READY_TIMEOUT_S
        last_log = 0.0
        async with httpx.AsyncClient(timeout=5.0) as client:
            while not self._stopping:
                status = "unreachable"
                try:
                    resp = await client.get(url)
                    data = resp.json()
                    status = data.get("worker_status", "unknown")
                    if data.get("model_loaded") and status == "idle":
                        return
                except Exception:
                    pass
                now = time.monotonic()
                if now > deadline:
                    raise TimeoutError(f"MiniCPM-o worker not ready after {WORKER_READY_TIMEOUT_S:.0f}s ({status})")
                if now - last_log > 15:
                    logger.info("Waiting for MiniCPM-o worker at %s (status=%s)", url, status)
                    last_log = now
                await asyncio.sleep(2.0)

    async def _run_session(self) -> None:
        """Prepare one duplex session and pump audio both ways until it ends."""
        async with websockets.connect(self.ws_url, max_size=64 * 1024 * 1024) as ws:
            await ws.send(json.dumps(self._prepare_message()))
            await self._await_prepared(ws)

            self.connection = ws
            self._connected_event.set()
            self._drain_send_queue()
            logger.info("MiniCPM-o duplex session ready")

            sender = asyncio.create_task(self._sender_loop(ws), name="minicpmo-sender")
            receiver = asyncio.create_task(self._receiver_loop(ws), name="minicpmo-receiver")
            try:
                done, _ = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    if task.exception() is not None:
                        logger.debug("MiniCPM-o task %s ended: %s", task.get_name(), task.exception())
            finally:
                for task in (sender, receiver):
                    task.cancel()
                await asyncio.gather(sender, receiver, return_exceptions=True)
                try:
                    await ws.send(json.dumps({"type": "stop"}))
                except Exception:
                    pass

    def _prepare_message(self) -> dict[str, Any]:
        """Build the prepare message from the active profile's instructions and voice sample."""
        msg: dict[str, Any] = {
            "type": "prepare",
            "system_prompt": f"{DUPLEX_PROMPT_PREFIX} {get_session_instructions()}",
            "max_slice_nums": 1,
        }
        voice_sample = get_voice_sample_path()
        if voice_sample:
            try:
                ref = load_reference_audio(voice_sample)
                msg["ref_audio_base64"] = base64.b64encode(ref.tobytes()).decode("ascii")
                logger.info("MiniCPM-o voice clone reference: %s (%.1fs)", voice_sample, len(ref) / MINICPMO_INPUT_SAMPLE_RATE)
            except Exception as e:
                logger.warning("Could not load voice sample %s, using the model's default voice: %s", voice_sample, e)
        return msg

    async def _await_prepared(self, ws: Any) -> None:
        """Wait for the worker to acknowledge prepare."""

        async def _wait() -> None:
            while True:
                msg = json.loads(await ws.recv())
                kind = msg.get("type")
                if kind == "prepared":
                    return
                if kind == "error":
                    raise RuntimeError(f"MiniCPM-o prepare failed: {msg.get('error')}")

        await asyncio.wait_for(_wait(), timeout=PREPARE_TIMEOUT_S)

    async def _restart_session(self) -> None:
        """End the current session; start_up opens a new one with the current profile."""
        self._restart_requested = True
        ws = self.connection
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    async def apply_personality(self, profile: str | None) -> str:
        """Switch profile; MiniCPM-o fixes the prompt and voice per session, so this restarts it."""
        try:
            from reachy_mini_conversation_app.config import set_custom_profile

            set_custom_profile(profile)
            try:
                get_session_instructions()
            except BaseException as e:  # the prompt loader exits on a broken profile
                logger.error("Failed to resolve personality content: %s", e)
                return f"Failed to apply personality: {e}"

            if self.connection is None:
                return "Applied personality. Will take effect on next connection."
            await self._restart_session()
            return "Applied personality. Restarting the MiniCPM-o session (this takes up to a minute)."
        except Exception as e:
            logger.error("Error applying personality '%s': %s", profile, e)
            return f"Failed to apply personality: {e}"

    async def get_available_voices(self) -> list[str]:
        """MiniCPM-o clones the profile's voice sample; there is no voice list."""
        return ["clone"]

    async def shutdown(self) -> None:
        """Shutdown the handler."""
        self._stopping = True
        ws = self.connection
        if ws is not None:
            try:
                await ws.send(json.dumps({"type": "stop"}))
                await ws.close()
            except Exception as e:
                logger.debug("MiniCPM-o close ignored: %s", e)
            finally:
                self.connection = None
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    # ── audio in ─────────────────────────────────────────────────────────────

    async def receive(self, frame: Tuple[int, NDArray[Any]]) -> None:
        """Buffer mic audio and queue it for the model in 1 s, 16 kHz chunks."""
        rate, audio = frame
        mono = to_mono_float32(audio)
        if len(mono):
            self._track_barge_in(mono, len(mono) / rate)
        if self._in_rate != rate:
            self._in_rate = rate
            self._in_buffer.clear()
            self._in_buffered = 0
        self._in_buffer.append(mono)
        self._in_buffered += len(mono)

        per_chunk = int(rate * CHUNK_SECONDS)
        if self._in_buffered < per_chunk:
            return
        joined = np.concatenate(self._in_buffer)
        while len(joined) >= per_chunk:
            chunk, joined = joined[:per_chunk], joined[per_chunk:]
            if rate != MINICPMO_INPUT_SAMPLE_RATE:
                chunk = resample(chunk, int(MINICPMO_INPUT_SAMPLE_RATE * CHUNK_SECONDS)).astype(np.float32)
            self._queue_chunk(chunk)
        self._in_buffer = [joined] if len(joined) else []
        self._in_buffered = len(joined)

    def _robot_speaking(self) -> bool:
        return time.monotonic() < self._playback_until

    def _track_barge_in(self, mono: NDArray[np.float32], duration_s: float) -> None:
        """Interrupt Reachy on sustained voice during playback; release after the visitor goes quiet."""
        if not self.barge_in:
            return
        if float(np.sqrt(np.mean(mono**2))) >= self.barge_in_rms:
            self._voiced_s += duration_s
            self._quiet_s = 0.0
        else:
            self._quiet_s += duration_s
            if self._quiet_s > BARGE_IN_GAP_S:
                self._voiced_s = 0.0

        if not self._barge_in_active and self._voiced_s >= BARGE_IN_TRIGGER_S and self._robot_speaking():
            logger.info("Barge-in: visitor spoke over Reachy; dropping queued speech")
            self._barge_in_active = True
            self._suppress_audio = True
            self._flush_playback()
            text = self._end_turn()
            if text:
                self.output_queue.put_nowait(AdditionalOutputs({"role": "assistant", "content": f"{text} …"}))
        elif self._barge_in_active and self._quiet_s >= BARGE_IN_RELEASE_S:
            logger.info("Barge-in released; model may answer")
            self._barge_in_active = False

    def _queue_chunk(self, chunk: NDArray[np.float32]) -> None:
        if self.connection is None:
            return  # no session: drop rather than replay stale audio later
        if self._send_queue.full():
            try:
                self._send_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self._send_queue.put_nowait(chunk)

    def _drain_send_queue(self) -> None:
        while not self._send_queue.empty():
            try:
                self._send_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def _echo_gate_closed(self) -> bool:
        if self._barge_in_active:
            return False  # the visitor is talking; never mute them
        return self.echo_gate and time.monotonic() < self._playback_until + ECHO_GATE_TAIL_S

    def _maybe_frame(self) -> str | None:
        """Return a JPEG of the latest camera frame if one is due."""
        camera = self.deps.camera_worker
        if not self.send_video or camera is None:
            return None
        now = time.monotonic()
        if now - self._last_frame_time < self.frame_interval_s:
            return None
        frame = camera.get_latest_frame()
        if frame is None:
            return None
        self._last_frame_time = now
        return encode_frame(frame)

    async def _sender_loop(self, ws: Any) -> None:
        while True:
            chunk = await self._send_queue.get()
            if self._echo_gate_closed():
                chunk = np.zeros_like(chunk)
            msg: dict[str, Any] = {
                "type": "audio_chunk",
                "audio_base64": base64.b64encode(chunk.astype(np.float32).tobytes()).decode("ascii"),
            }
            if self._barge_in_active:
                msg["force_listen"] = True
            frame_b64 = self._maybe_frame()
            if frame_b64:
                msg["frame_base64_list"] = [frame_b64]
            await ws.send(json.dumps(msg))
            await _notify(self.chunk_observers, chunk)

    # ── model out ────────────────────────────────────────────────────────────

    async def _receiver_loop(self, ws: Any) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            kind = msg.get("type")
            if kind == "audio_only":
                await self._handle_audio(msg.get("audio_data"))
            elif kind == "result":
                await self._handle_result(msg)
            elif kind == "error":
                logger.warning("MiniCPM-o worker error: %s", msg.get("error"))
            elif kind in ("timeout", "stopped"):
                logger.info("MiniCPM-o session %s", kind)
                return

    async def _handle_audio(self, audio_b64: str | None) -> None:
        """Queue model speech for playback and drive the head wobble from it."""
        if not audio_b64 or self._suppress_audio:
            return
        pcm = np.frombuffer(base64.b64decode(audio_b64), dtype=np.float32)
        if not len(pcm):
            return
        pcm16 = (np.clip(pcm, -1.0, 1.0) * 32767).astype(np.int16)
        if self.deps.head_wobbler is not None:
            self.deps.head_wobbler.feed(base64.b64encode(pcm16.tobytes()).decode("ascii"))

        now = time.monotonic()
        self._playback_until = max(now, self._playback_until) + len(pcm16) / MINICPMO_OUTPUT_SAMPLE_RATE
        self.last_activity_time = time.monotonic()
        await self.output_queue.put((MINICPMO_OUTPUT_SAMPLE_RATE, pcm16.reshape(1, -1)))

    async def _handle_result(self, result: dict[str, Any]) -> None:
        """Track speak/listen turns and publish each turn's transcript when the model yields."""
        self._track_latency(result)
        is_listen = bool(result.get("is_listen", True))
        text = result.get("text") or ""

        if not is_listen:
            if self._barge_in_active:
                # Still interrupting: anything said now belongs to the abandoned answer.
                pass
            else:
                if not self._speaking:
                    self._suppress_audio = False  # a fresh turn after the interruption
                self._speaking = True
                if text:
                    self._turn_text.append(text)
                self.last_activity_time = time.monotonic()
        elif self._speaking:
            # Queued speech keeps playing: the model often finishes generating before playback does.
            await self._end_turn_async()

        await _notify(self.result_observers, result)

    def _flush_playback(self) -> None:
        clear_queue = getattr(self, "_clear_queue", None)
        if callable(clear_queue):
            clear_queue()
        if self.deps.head_wobbler is not None:
            self.deps.head_wobbler.reset()
        self._playback_until = time.monotonic()

    async def _end_turn_async(self) -> None:
        text = self._end_turn()
        if text:
            await self.output_queue.put(AdditionalOutputs({"role": "assistant", "content": text}))

    def _end_turn(self) -> str:
        text = SPECIAL_TOKEN_RE.sub("", "".join(self._turn_text)).strip()
        self._turn_text.clear()
        self._speaking = False
        return text

    def _track_latency(self, result: dict[str, Any]) -> None:
        """Log how close the worker is to real time (each chunk must finish within ~1 s)."""
        self._results_seen += 1
        wall = result.get("wall_clock_ms")
        if isinstance(wall, (int, float)):
            self._wall_ms_window.append(float(wall))
        if self._results_seen % 30 == 0 and self._wall_ms_window:
            avg = sum(self._wall_ms_window) / len(self._wall_ms_window)
            peak = max(self._wall_ms_window)
            level = logging.WARNING if avg > 900 else logging.INFO
            logger.log(
                level,
                "MiniCPM-o per-chunk latency avg=%.0fms max=%.0fms kv=%s",
                avg, peak, result.get("kv_cache_length"),
            )
            self._wall_ms_window.clear()

    async def emit(self) -> Tuple[int, NDArray[np.int16]] | AdditionalOutputs | None:
        """Emit audio frames and transcript messages to the stream."""
        return await wait_for_item(self.output_queue)  # type: ignore[no-any-return]
