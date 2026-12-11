import asyncio
import base64
import ctypes
import gc
import hashlib
import inspect
import io
import json
import math
import os
import re
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

# Apply thread and CUDA allocator caps before importing numpy or torch so BLAS/OpenMP
# thread pools and memory allocators initialize with bounded defaults.
DEVICE = os.getenv("VIENEU_DEVICE", "cpu")
THREADS = int(os.getenv("VIENEU_THREADS", str(min(max((os.cpu_count() or 2) // 2, 1), 8))))
for _thread_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_env, str(max(1, THREADS)))
if DEVICE.lower().startswith("cuda"):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_ID = os.getenv("VIENEU_MODEL_ID", "pnnbao-ump/VieNeu-TTS-v3-Turbo")
MODEL_DIR = os.getenv("VIENEU_MODEL_DIR", str(DEFAULT_MODEL_DIR))
MODEL_FILE = os.getenv("VIENEU_MODEL_FILE", "")
MODE = os.getenv("VIENEU_MODE", "v3turbo")
BACKEND = os.getenv("VIENEU_BACKEND", "auto")
PRECISION = os.getenv("VIENEU_PRECISION", "fp32")
N_GPU_LAYERS = int(os.getenv("VIENEU_N_GPU_LAYERS", "0"))
N_CTX = int(os.getenv("VIENEU_N_CTX", "2048"))
MAX_BATCH_SIZE = int(os.getenv("VIENEU_MAX_BATCH_SIZE", "32"))
MAX_STREAMS = int(os.getenv("VIENEU_MAX_STREAMS", "16"))
MAX_PENDING_REQUESTS = max(1, int(os.getenv("VIENEU_MAX_PENDING_REQUESTS", "16")))
BABBLE_RETRIES = int(os.getenv("VIENEU_BABBLE_RETRIES", "2"))
APPLY_WATERMARK = os.getenv("VIENEU_APPLY_WATERMARK", "true").lower() == "true"

SAMPLE_RATE = int(os.getenv("VIENEU_SAMPLE_RATE", "48000"))
SUPPORTED_SAMPLE_RATES = (8000, 16000, 22050, 24000, 44100, 48000)
DEFAULT_VOICE = os.getenv("VIENEU_DEFAULT_VOICE", "Thục Đoan (Nữ - Miền Nam)")
API_KEY = os.getenv("TTS_API_KEY", "")
PRELOAD = os.getenv("VIENEU_PRELOAD", "true").lower() == "true"
USE_FAKE_ENGINE = os.getenv("VIENEU_FAKE", "false").lower() == "true"
MAX_CHARS_DEFAULT = int(os.getenv("VIENEU_MAX_CHARS", "20000"))
MAX_BATCH_TOTAL_CHARS = max(MAX_CHARS_DEFAULT, int(os.getenv("VIENEU_MAX_BATCH_CHARS", "100000")))
MAX_UPLOAD_BYTES = int(os.getenv("VIENEU_MAX_UPLOAD_MB", "20")) * 1024 * 1024
MAX_CUSTOM_VOICES = max(1, int(os.getenv("VIENEU_MAX_CUSTOM_VOICES", "200")))
MAX_PHONEME_DICT_ENTRIES = max(1, int(os.getenv("VIENEU_MAX_PHONEME_DICT_ENTRIES", "10000")))
MEMORY_TRIM_INTERVAL = max(0, int(os.getenv("VIENEU_MEMORY_TRIM_INTERVAL", "25")))
MAX_CUDA_GRAPHS = max(1, int(os.getenv("VIENEU_MAX_CUDA_GRAPHS", "8")))
IDLE_UNLOAD_SECONDS = max(0, int(os.getenv("VIENEU_IDLE_UNLOAD_SECONDS", "0")))
CUSTOM_VOICES_PATH = os.getenv("VIENEU_CUSTOM_VOICES_PATH", str(Path(MODEL_DIR) / "custom_voices.json"))
PHONEME_DICT_PATH = os.getenv("VIENEU_PHONEME_DICT_PATH", "")
ALLOWED_REF_DIR = os.getenv("VIENEU_ALLOWED_REF_DIR", "")
CORS_ORIGINS = [origin.strip() for origin in os.getenv("VIENEU_CORS_ORIGINS", "*").split(",") if origin.strip()]

BENCHMARK_DIR = Path(os.getenv("VIENEU_BENCHMARK_DIR", "benchmarks"))
BENCHMARK_LATEST_PATH = BENCHMARK_DIR / "latest.json"
VOICE_PATH = Path(__file__).with_name("voices.json")
STATIC_DIR = Path(__file__).resolve().parent / "static"

_VOICE_NAME_RE = re.compile(r"[^\W_][\w .\-]{0,63}")
_CLIP_EXTS = {".wav": ".wav", ".mp3": ".mp3", ".flac": ".flac", ".ogg": ".ogg", ".m4a": ".m4a"}

EMOTION_TAGS = [
    {
        "tag": "[cười]",
        "aliases": ["[cuoi]", "[chuckle]", "<|emotion_1|>"],
        "description": "Tiếng cười / bật cười",
    },
    {
        "tag": "[thở dài]",
        "aliases": ["[tho dai]", "[sigh]", "<|emotion_2|>"],
        "description": "Tiếng thở dài",
    },
    {
        "tag": "[hắng giọng]",
        "aliases": ["[hang giong]", "[clear throat]", "<|emotion_3|>"],
        "description": "Tiếng hắng giọng",
    },
]


def _has_rocm_runtime() -> bool:
    return Path("/dev/kfd").exists() or Path("/opt/rocm").exists()


def _clear_rocm_execstack() -> None:
    if not (_has_rocm_runtime() or os.getenv("VIENEU_CLEAR_EXECSTACK", "").lower() in {"1", "true"}):
        return
    try:
        for base in sys.path:
            site = Path(base)
            if not site.is_dir() or ("site-packages" not in str(site) and "dist-packages" not in str(site)):
                continue
            for p in site.rglob("*.so*"):
                if p.is_symlink() or not p.is_file():
                    continue
                with open(p, "rb") as f:
                    data = f.read(4096)
                if len(data) < 64 or data[:4] != b"\x7fELF":
                    continue
                e_phoff = struct.unpack("<Q", data[32:40])[0]
                e_phentsize, e_phnum = struct.unpack("<HH", data[54:58])
                for i in range(e_phnum):
                    off = e_phoff + i * e_phentsize
                    if off + 8 > len(data):
                        break
                    p_type, p_flags = struct.unpack("<II", data[off : off + 8])
                    if p_type == 0x6474E551 and (p_flags & 1):
                        with open(p, "r+b") as f:
                            f.seek(off + 4)
                            f.write(struct.pack("<I", p_flags & ~1))
    except Exception:
        pass


_clear_rocm_execstack()

# On AMD ROCm, disable fused CUDA graph by default to prevent hipGraph multinomial issues
if "VIENEU_FUSED_FRAME" not in os.environ and DEVICE.lower() != "cpu" and _has_rocm_runtime():
    try:
        import torch
        if getattr(torch.version, "hip", None) is not None:
            os.environ["VIENEU_FUSED_FRAME"] = "0"
    except Exception:
        pass


def _load_initial_phoneme_dict() -> dict[str, str]:
    if not PHONEME_DICT_PATH:
        return {}
    try:
        path = Path(PHONEME_DICT_PATH)
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {
                    str(k).strip(): str(v).strip()
                    for k, v in data.items()
                    if str(k).strip() and str(v).strip()
                }
    except Exception:
        pass
    return {}


def _custom_voices_meta_path() -> Path:
    return Path(CUSTOM_VOICES_PATH).with_suffix(".meta.json")


def _load_initial_custom_voices() -> dict[str, dict[str, Any]]:
    meta_path = _custom_voices_meta_path()
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): v for k, v in data.items() if isinstance(v, dict)}
    except Exception:
        pass
    return {}


def _save_custom_voices_meta(voices_map: dict[str, dict[str, Any]]) -> None:
    meta_path = _custom_voices_meta_path()
    try:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(voices_map, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def _load_libc_malloc_trim() -> Optional[Callable[[int], int]]:
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        fn = libc.malloc_trim
        fn.argtypes = [ctypes.c_size_t]
        fn.restype = ctypes.c_int
        return fn
    except Exception:
        return None


_MALLOC_TRIM = _load_libc_malloc_trim()
_PROCESS_HANDLE: Any = None


def _get_process_rss_mb() -> Optional[float]:
    global _PROCESS_HANDLE
    try:
        if _PROCESS_HANDLE is None:
            import psutil

            _PROCESS_HANDLE = psutil.Process(os.getpid())
        return round(float(_PROCESS_HANDLE.memory_info().rss / (1024 * 1024)), 2)
    except Exception:
        return None


engine: Optional["TTSEngine"] = None
last_benchmark: Optional[dict[str, Any]] = None
engine_lock = threading.Lock()
registry_lock = threading.Lock()
stream_semaphore = threading.BoundedSemaphore(max(1, MAX_STREAMS))
pending_semaphore = threading.BoundedSemaphore(MAX_PENDING_REQUESTS)
pending_lock = threading.Lock()
pending_requests = 0
active_streams_lock = threading.Lock()
active_streams = 0
stats_lock = threading.Lock()
total_requests = 0
memory_trims = 0
_last_activity_ts = time.monotonic()
custom_voices: dict[str, dict[str, Any]] = _load_initial_custom_voices()
server_phoneme_dict: dict[str, str] = _load_initial_phoneme_dict()


def reclaim_memory(*, force_gc: bool = False, clear_cuda: bool = False) -> bool:
    """Release unreachable Python objects, CUDA cache (if torch is loaded), and glibc heap pages."""
    global memory_trims
    if force_gc:
        gc.collect()
    if clear_cuda and "torch" in sys.modules:
        try:
            torch_mod = sys.modules["torch"]
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except Exception:
            pass
    trimmed = False
    if _MALLOC_TRIM is not None:
        try:
            trimmed = bool(_MALLOC_TRIM(0))
        except Exception:
            trimmed = False
    with stats_lock:
        memory_trims += 1
    return trimmed


def _maybe_reclaim_after_request(*, heavy: bool = False) -> None:
    global total_requests, _last_activity_ts
    should_reclaim = heavy
    with stats_lock:
        total_requests += 1
        _last_activity_ts = time.monotonic()
        if not should_reclaim and MEMORY_TRIM_INTERVAL > 0 and (total_requests % MEMORY_TRIM_INTERVAL == 0):
            should_reclaim = True
    if should_reclaim:
        reclaim_memory(force_gc=True, clear_cuda=True)


def _unload_engine_locked() -> None:
    global engine
    if engine is not None:
        try:
            engine.close()
        except Exception:
            pass
        engine = None
        reclaim_memory(force_gc=True, clear_cuda=True)


def _try_idle_unload() -> bool:
    if IDLE_UNLOAD_SECONDS <= 0 or engine is None:
        return False
    if not engine_lock.acquire(blocking=False):
        return False
    try:
        if engine is None:
            return False
        with active_streams_lock:
            if active_streams > 0:
                return False
        with pending_lock:
            if pending_requests > 0:
                return False
        with stats_lock:
            if (time.monotonic() - _last_activity_ts) < IDLE_UNLOAD_SECONDS:
                return False
        _unload_engine_locked()
        return True
    finally:
        engine_lock.release()


def _shutdown_unload_engine() -> None:
    with engine_lock:
        _unload_engine_locked()


@contextmanager
def _admit_request() -> Iterator[None]:
    """Bound concurrent queued requests so overload fails fast with HTTP 429."""
    global pending_requests, _last_activity_ts
    if not pending_semaphore.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail=f"Máy chủ đang bận (tối đa {MAX_PENDING_REQUESTS} yêu cầu chờ xử lý). Vui lòng thử lại sau.",
            headers={"Retry-After": "1"},
        )
    with pending_lock:
        pending_requests += 1
    with stats_lock:
        _last_activity_ts = time.monotonic()
    try:
        yield
    finally:
        with pending_lock:
            pending_requests = max(0, pending_requests - 1)
        pending_semaphore.release()


async def _idle_unload_watchdog() -> None:
    interval = float(min(30, max(5, IDLE_UNLOAD_SECONDS // 2)))
    while True:
        await asyncio.sleep(interval)
        await run_in_threadpool(_try_idle_unload)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if PRELOAD:
        get_engine()
    watchdog_task = asyncio.create_task(_idle_unload_watchdog()) if IDLE_UNLOAD_SECONDS > 0 else None
    try:
        yield
    finally:
        if watchdog_task is not None:
            watchdog_task.cancel()
            try:
                await watchdog_task
            except asyncio.CancelledError:
                pass
        await run_in_threadpool(_shutdown_unload_engine)


app = FastAPI(title="VieNeu TTS Server", version="1.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS or ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-Id", "X-Sample-Rate", "X-Synthesis-Ms", "X-VieNeu-Ignored", "X-Turn-Count"],
)
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Request & Options Schemas
# ---------------------------------------------------------------------------

class InferenceParamsMixin(BaseModel):
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_k: Optional[int] = Field(default=None, ge=1, le=1024)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.0)
    repetition_window: Optional[int] = Field(default=None, ge=1, le=1024)
    max_chars: Optional[int] = Field(default=None, ge=64, le=512)
    denoise: bool = Field(default=True)
    use_ref_codes: bool = Field(default=True)
    apply_watermark: Optional[bool] = Field(default=None)
    phoneme_dict: Optional[dict[str, str]] = Field(default=None)
    sample_rate: Optional[int] = Field(default=None)
    # Optional v3nano knobs (only forwarded when explicitly provided)
    steps: Optional[int] = Field(default=None, ge=1, le=64)
    cfg: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    sway: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    seed: Optional[int] = Field(default=None)


class SpeechRequest(InferenceParamsMixin):
    model: str = Field(default="vieneu-v3-turbo")
    input: str
    voice: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_audio_base64: Optional[str] = None
    response_format: str = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    stream: bool = Field(default=False)
    stream_format: str = Field(default="audio")


class IndexStreamRequest(InferenceParamsMixin):
    text: str
    character: Optional[str] = None
    format: str = Field(default="pcm")
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    ref_audio: Optional[str] = None
    ref_audio_base64: Optional[str] = None
    stream: bool = Field(default=False)


class BatchSpeechRequest(InferenceParamsMixin):
    inputs: list[str] = Field(min_length=1, max_length=100)
    voice: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_audio_base64: Optional[str] = None
    response_format: str = Field(default="wav")
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    batch_size: Optional[int] = Field(default=None, ge=1, le=128)


class ConversationTurn(BaseModel):
    text: str
    voice: Optional[str] = None
    character: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_audio_base64: Optional[str] = None
    pause_ms: Optional[int] = Field(default=None, ge=0, le=10000)


class ConversationRequest(InferenceParamsMixin):
    turns: list[ConversationTurn] = Field(min_length=1, max_length=100)
    response_format: str = Field(default="wav")
    default_pause_ms: int = Field(default=350, ge=0, le=10000)
    batch_size: Optional[int] = Field(default=None, ge=1, le=128)


class PhonemeDictUpdateRequest(BaseModel):
    entries: dict[str, str]
    replace: bool = Field(default=False)


class BenchmarkRequest(BaseModel):
    text: Optional[str] = None
    texts: Optional[list[str]] = Field(default=None, max_length=50)
    voice: Optional[str] = None
    format: str = Field(default="pcm")
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    sample_rate: Optional[int] = None
    cold_start: bool = Field(default=False)


@dataclass
class InferenceOptions:
    speed: float = 1.0
    sample_rate: int = SAMPLE_RATE
    temperature: Optional[float] = None
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    repetition_penalty: Optional[float] = None
    repetition_window: Optional[int] = None
    max_chars: Optional[int] = None
    denoise: bool = True
    use_ref_codes: bool = True
    apply_watermark: Optional[bool] = None
    phoneme_dict: Optional[dict[str, str]] = None
    batch_size: Optional[int] = None
    steps: Optional[int] = None
    cfg: Optional[float] = None
    sway: Optional[float] = None
    seed: Optional[int] = None

    @classmethod
    def from_request(
        cls,
        req: InferenceParamsMixin,
        *,
        speed: float = 1.0,
        batch_size: Optional[int] = None,
    ) -> "InferenceOptions":
        target_rate = validate_sample_rate(req.sample_rate)
        merged_dict = merge_phoneme_dict(req.phoneme_dict)
        return cls(
            speed=speed,
            sample_rate=target_rate,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            repetition_window=req.repetition_window,
            max_chars=req.max_chars,
            denoise=req.denoise,
            use_ref_codes=req.use_ref_codes,
            apply_watermark=req.apply_watermark,
            phoneme_dict=merged_dict,
            batch_size=batch_size,
            steps=req.steps,
            cfg=req.cfg,
            sway=req.sway,
            seed=req.seed,
        )

    def has_advanced_overrides(self, default_sample_rate: int) -> bool:
        return any(
            [
                self.sample_rate != default_sample_rate,
                self.temperature is not None,
                self.top_k is not None,
                self.top_p is not None,
                self.repetition_penalty is not None,
                self.repetition_window is not None,
                self.max_chars is not None,
                not self.denoise,
                not self.use_ref_codes,
                self.apply_watermark is not None,
                bool(self.phoneme_dict),
                self.batch_size is not None,
                self.steps is not None,
                self.cfg is not None,
                self.sway is not None,
                self.seed is not None,
            ]
        )


# ---------------------------------------------------------------------------
# Audio Processing & Streaming Utilities
# ---------------------------------------------------------------------------

def ensure_even_pcm(pcm: bytes) -> bytes:
    return pcm if len(pcm) % 2 == 0 else pcm[:-1]


def float32_to_pcm16(samples: np.ndarray) -> bytes:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if arr.size == 0:
        return b""
    if arr.ndim != 1:
        arr = arr.ravel()
    chunk_len = 65536
    if arr.size <= chunk_len:
        buf = np.clip(arr, -1.0, 1.0)
        buf *= 32767.0
        return buf.astype("<i2", copy=False).tobytes()
    total = arr.size
    out = bytearray(total * 2)
    out_i2 = np.frombuffer(out, dtype="<i2")
    scratch = np.empty(chunk_len, dtype=np.float32)
    for start in range(0, total, chunk_len):
        end = min(start + chunk_len, total)
        sub = scratch[: end - start]
        np.clip(arr[start:end], -1.0, 1.0, out=sub)
        sub *= 32767.0
        out_i2[start:end] = sub
    del out_i2, scratch
    return bytes(out)


def pcm16_to_float32(pcm: bytes) -> np.ndarray:
    clean = ensure_even_pcm(pcm)
    if not clean:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(clean, dtype="<i2").astype(np.float32) / 32768.0


def resample_float32(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if src_rate == dst_rate or arr.size == 0:
        return arr
    try:
        import soxr

        return np.asarray(soxr.resample(arr, src_rate, dst_rate, quality="HQ"), dtype=np.float32)
    except Exception:
        out_len = max(1, int(round(arr.size * dst_rate / src_rate)))
        if arr.size == 1:
            return np.full(out_len, arr[0], dtype=np.float32)
        src_x = np.linspace(0.0, 1.0, num=arr.size, endpoint=True)
        dst_x = np.linspace(0.0, 1.0, num=out_len, endpoint=True)
        return np.interp(dst_x, src_x, arr).astype(np.float32)


class StreamResampler:
    """Chunk-by-chunk resampler using soxr when available, with numpy linear fallback."""

    def __init__(self, src_rate: int, dst_rate: int) -> None:
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self._rs = None
        if src_rate != dst_rate:
            try:
                import soxr

                self._rs = soxr.ResampleStream(src_rate, dst_rate, 1, dtype="float32", quality="HQ")
            except Exception:
                self._rs = None

    def __call__(self, chunk: np.ndarray, last: bool = False) -> np.ndarray:
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if self.src_rate == self.dst_rate:
            return arr
        if self._rs is not None:
            return np.asarray(self._rs.resample_chunk(arr, last=last), dtype=np.float32)
        if arr.size == 0:
            return np.zeros(0, dtype=np.float32)
        return resample_float32(arr, self.src_rate, self.dst_rate)

    def close(self) -> None:
        self._rs = None


def _wav_header(data_size: int, sample_rate: int) -> bytes:
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size if data_size != 0xFFFFFFFF else 0xFFFFFFFF,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        data_size,
    )


def pcm_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    clean = ensure_even_pcm(pcm)
    return _wav_header(len(clean), sample_rate) + clean


def streaming_wav_header(sample_rate: int) -> bytes:
    """44-byte WAV header with 0xFFFFFFFF sizes so players start immediately on stream."""
    return _wav_header(0xFFFFFFFF, sample_rate)


def silence_pcm(duration_ms: int, sample_rate: int) -> bytes:
    if duration_ms <= 0:
        return b""
    frames = int(round(sample_rate * duration_ms / 1000.0))
    return b"\x00\x00" * max(0, frames)


def wav_to_pcm_mono(wav_bytes: bytes, target_sample_rate: int = SAMPLE_RATE) -> bytes:
    if not wav_bytes.startswith(b"RIFF"):
        return ensure_even_pcm(wav_bytes)
    wav_buf = io.BytesIO(wav_bytes)
    with wave.open(wav_buf, "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        pcm = wav.readframes(wav.getnframes())

    if channels == 1 and sample_width == 2 and sample_rate == target_sample_rate:
        return ensure_even_pcm(pcm)

    if sample_width == 1:
        samples = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(ensure_even_pcm(pcm), dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 4:
        samples = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 4)], dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    if channels > 1:
        usable = (samples.size // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)

    if sample_rate != target_sample_rate:
        samples = resample_float32(samples, sample_rate, target_sample_rate)

    return ensure_even_pcm(float32_to_pcm16(samples))


def wav_to_pcm_24k_mono(wav_bytes: bytes) -> bytes:
    return wav_to_pcm_mono(wav_bytes, 24000)


def array_to_pcm16(data: Any) -> bytes:
    try:
        array = np.asarray(data)
        if array.dtype.kind == "f":
            return float32_to_pcm16(array)
        if array.ndim > 1:
            array = array.mean(axis=1)
        return ensure_even_pcm(array.astype("<i2").tobytes())
    except Exception:
        return bytes(data)


def _audio_stream_body(pcm_chunks: Iterator[bytes], fmt: str, sample_rate: int) -> Iterator[bytes]:
    try:
        if fmt == "wav":
            yield streaming_wav_header(sample_rate)
        for chunk in pcm_chunks:
            if chunk:
                yield ensure_even_pcm(chunk)
    finally:
        close_fn = getattr(pcm_chunks, "close", None)
        if callable(close_fn):
            close_fn()


def _sse_stream_body(pcm_chunks: Iterator[bytes], fmt: str, sample_rate: int) -> Iterator[bytes]:
    def ev(payload: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")

    total_samples = 0
    try:
        if fmt == "wav":
            yield ev({"type": "speech.audio.delta", "audio": base64.b64encode(streaming_wav_header(sample_rate)).decode()})
        for chunk in pcm_chunks:
            clean = ensure_even_pcm(chunk)
            if not clean:
                continue
            total_samples += len(clean) // 2
            yield ev({"type": "speech.audio.delta", "audio": base64.b64encode(clean).decode()})
        yield ev(
            {
                "type": "speech.audio.done",
                "usage": {
                    "output_samples": total_samples,
                    "sample_rate": sample_rate,
                    "seconds": round(total_samples / max(sample_rate, 1), 3),
                },
            }
        )
    finally:
        close_fn = getattr(pcm_chunks, "close", None)
        if callable(close_fn):
            close_fn()


# ---------------------------------------------------------------------------
# Engine Layer
# ---------------------------------------------------------------------------

class TTSEngine:
    sample_rate: int
    native_sample_rate: int

    def synthesize_pcm(
        self,
        text: str,
        voice: Optional[dict[str, Any]] = None,
        speed: float = 1.0,
        ref_audio: Optional[str] = None,
    ) -> bytes:
        raise NotImplementedError

    def synthesize_pcm_advanced(
        self,
        text: str,
        voice: Optional[dict[str, Any]] = None,
        ref_audio: Optional[str] = None,
        options: Optional[InferenceOptions] = None,
    ) -> bytes:
        opts = options or InferenceOptions(sample_rate=self.sample_rate)
        pcm = self.synthesize_pcm(text, voice=voice, speed=opts.speed, ref_audio=ref_audio)
        if opts.sample_rate != self.sample_rate:
            samples = pcm16_to_float32(pcm)
            pcm = float32_to_pcm16(resample_float32(samples, self.sample_rate, opts.sample_rate))
        return pcm

    def synthesize_stream(
        self,
        text: str,
        voice: Optional[dict[str, Any]] = None,
        ref_audio: Optional[str] = None,
        options: Optional[InferenceOptions] = None,
    ) -> Iterator[bytes]:
        opts = options or InferenceOptions(sample_rate=self.sample_rate)
        pcm = self.synthesize_pcm_advanced(text, voice=voice, ref_audio=ref_audio, options=opts)
        chunk_bytes = max(2, int(opts.sample_rate * 0.1) * 2)
        for offset in range(0, len(pcm), chunk_bytes):
            yield pcm[offset : offset + chunk_bytes]

    def synthesize_batch(
        self,
        texts: list[str],
        voice: Optional[dict[str, Any]] = None,
        ref_audio: Optional[str] = None,
        options: Optional[InferenceOptions] = None,
    ) -> list[bytes]:
        return [
            self.synthesize_pcm_advanced(t, voice=voice, ref_audio=ref_audio, options=options)
            for t in texts
        ]

    def enroll_voice(
        self,
        name: str,
        ref_audio: str,
        denoise: bool = True,
        description: str = "",
        persist: bool = True,
    ) -> dict[str, Any]:
        raise HTTPException(status_code=501, detail="Engine hiện tại không hỗ trợ đăng ký giọng.")

    def delete_voice(self, name: str, persist: bool = True) -> None:
        raise HTTPException(status_code=501, detail="Engine hiện tại không hỗ trợ xóa giọng.")

    def denoise_audio(self, ref_audio: str) -> tuple[bytes, int]:
        raise HTTPException(status_code=501, detail="Engine hiện tại không hỗ trợ lọc nhiễu.")

    def supports_concurrent_streaming(self) -> bool:
        return False

    def trim_caches(self) -> None:
        return None

    def close(self) -> None:
        return None


class FakeEngine(TTSEngine):
    def __init__(self, sample_rate: int = SAMPLE_RATE):
        self.sample_rate = sample_rate
        self.native_sample_rate = sample_rate
        self._enrolled_voices: dict[str, dict[str, Any]] = {}

    def _generate_pcm(
        self,
        text: str,
        voice: Optional[dict[str, Any]] = None,
        speed: float = 1.0,
        target_rate: Optional[int] = None,
    ) -> bytes:
        rate = target_rate or self.sample_rate
        duration = max(0.25, min(2.0, len(text) / 24.0 / max(speed, 0.25)))
        frames = int(rate * duration)
        v_name = voice["name"] if voice else "clone"
        freq = 420 + (sum(ord(ch) for ch in v_name) % 180)
        t = np.arange(frames, dtype=np.float32) / float(rate)
        wave_arr = 0.28 * np.sin(2.0 * math.pi * freq * t)
        return float32_to_pcm16(wave_arr)

    def synthesize_pcm(
        self,
        text: str,
        voice: Optional[dict[str, Any]] = None,
        speed: float = 1.0,
        ref_audio: Optional[str] = None,
    ) -> bytes:
        return self._generate_pcm(text, voice=voice, speed=speed, target_rate=self.sample_rate)

    def synthesize_pcm_advanced(
        self,
        text: str,
        voice: Optional[dict[str, Any]] = None,
        ref_audio: Optional[str] = None,
        options: Optional[InferenceOptions] = None,
    ) -> bytes:
        opts = options or InferenceOptions(sample_rate=self.sample_rate)
        return self._generate_pcm(text, voice=voice, speed=opts.speed, target_rate=opts.sample_rate)

    def synthesize_stream(
        self,
        text: str,
        voice: Optional[dict[str, Any]] = None,
        ref_audio: Optional[str] = None,
        options: Optional[InferenceOptions] = None,
    ) -> Iterator[bytes]:
        opts = options or InferenceOptions(sample_rate=self.sample_rate)
        pcm = self._generate_pcm(text, voice=voice, speed=opts.speed, target_rate=opts.sample_rate)
        chunk_bytes = max(2, int(opts.sample_rate * 0.1) * 2)
        for offset in range(0, len(pcm), chunk_bytes):
            yield pcm[offset : offset + chunk_bytes]

    def synthesize_batch(
        self,
        texts: list[str],
        voice: Optional[dict[str, Any]] = None,
        ref_audio: Optional[str] = None,
        options: Optional[InferenceOptions] = None,
    ) -> list[bytes]:
        return [
            self.synthesize_pcm_advanced(t, voice=voice, ref_audio=ref_audio, options=options)
            for t in texts
        ]

    def enroll_voice(
        self,
        name: str,
        ref_audio: str,
        denoise: bool = True,
        description: str = "",
        persist: bool = True,
    ) -> dict[str, Any]:
        entry = {
            "id": name,
            "name": name,
            "label": f"{name} — {description}" if description else name,
            "description": description,
            "source": "custom",
            "denoise": denoise,
            "persisted": persist,
        }
        self._enrolled_voices[name] = entry
        return entry

    def delete_voice(self, name: str, persist: bool = True) -> None:
        self._enrolled_voices.pop(name, None)

    def denoise_audio(self, ref_audio: str) -> tuple[bytes, int]:
        raw = Path(ref_audio).read_bytes()
        if raw.startswith(b"RIFF"):
            pcm = wav_to_pcm_mono(raw, 44100)
        else:
            pcm = silence_pcm(250, 44100)
        return pcm_to_wav(pcm, 44100), 44100

    def supports_concurrent_streaming(self) -> bool:
        return True


class VieNeuEngine(TTSEngine):
    def __init__(self) -> None:
        self.sample_rate = SAMPLE_RATE
        self.tts = self._load_sdk()
        default_native = 48000 if MODE == "v3turbo" else 24000
        self.native_sample_rate = int(getattr(self.tts, "sample_rate", default_native))
        self._sdk_voice_ids_by_key: Optional[dict[str, str]] = None
        self._sig_param_cache: dict[Any, tuple[bool, frozenset[str]]] = {}

    def trim_caches(self) -> None:
        tts_obj = getattr(self, "tts", None)
        batch_engine = getattr(tts_obj, "_batch_engine", None)
        graphs = getattr(batch_engine, "_graphs", None)
        if isinstance(graphs, dict) and len(graphs) > MAX_CUDA_GRAPHS:
            graphs.clear()
            reclaim_memory(force_gc=True, clear_cuda=True)

    def close(self) -> None:
        tts_obj = getattr(self, "tts", None)
        if tts_obj is not None:
            close_fn = getattr(tts_obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        self.tts = None
        self._sdk_voice_ids_by_key = None
        self._sig_param_cache.clear()

    def _load_sdk(self) -> Any:
        try:
            from vieneu import Vieneu
        except ImportError as exc:
            raise RuntimeError(
                "Không import được SDK vieneu. Cài dependencies bằng `pip install -r requirements.txt`."
            ) from exc

        Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
        mode = os.getenv("VIENEU_MODE", MODE)
        full_kwargs: dict[str, Any] = {
            "mode": mode,
            "backbone_repo": MODEL_ID,
            "device": DEVICE,
            "backend": BACKEND,
            "precision": PRECISION,
            "threads": THREADS,
            "max_batch_size": MAX_BATCH_SIZE,
            "max_streams": MAX_STREAMS,
            "babble_retries": BABBLE_RETRIES,
        }
        if MODEL_FILE:
            full_kwargs["backbone_filename"] = MODEL_FILE

        attempts = [
            full_kwargs,
            {"mode": mode, "backbone_repo": MODEL_ID, "device": DEVICE},
            {"mode": mode, "backbone_repo": MODEL_ID},
            {"mode": mode},
            {},
        ]
        if MODEL_FILE:
            attempts.insert(
                1,
                {"mode": mode, "backbone_repo": MODEL_ID, "backbone_filename": MODEL_FILE, "device": DEVICE},
            )

        last_error: Optional[Exception] = None
        for kwargs in attempts:
            try:
                return Vieneu(**kwargs)
            except Exception as exc:
                last_error = exc
                reclaim_memory(force_gc=True, clear_cuda=True)
                continue
        raise RuntimeError(f"Không khởi tạo được Vieneu SDK: {last_error}")

    def supports_concurrent_streaming(self) -> bool:
        return (
            DEVICE.lower().startswith("cuda")
            and MODE == "v3turbo"
            and hasattr(self.tts, "infer_stream")
        )

    def _filter_kwargs_for_callable(self, fn: Any, candidate: dict[str, Any]) -> dict[str, Any]:
        cleaned = {k: v for k, v in candidate.items() if v is not None}
        cached = self._sig_param_cache.get(fn)
        if cached is None:
            try:
                sig = inspect.signature(fn)
            except (TypeError, ValueError):
                return cleaned
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            cached = (has_var_kw, frozenset(params.keys()))
            if len(self._sig_param_cache) > 64:
                self._sig_param_cache.clear()
            self._sig_param_cache[fn] = cached
        has_var_kw, param_names = cached
        if has_var_kw:
            return cleaned
        return {k: v for k, v in cleaned.items() if k in param_names}

    def _build_infer_kwargs(
        self,
        fn: Any,
        *,
        text: Optional[str] = None,
        texts: Optional[list[str]] = None,
        voice: Any = None,
        ref_audio: Optional[str] = None,
        options: Optional[InferenceOptions] = None,
    ) -> dict[str, Any]:
        opts = options or InferenceOptions(sample_rate=self.sample_rate)
        candidate: dict[str, Any] = {}
        if texts is not None:
            candidate["texts"] = texts
        elif text is not None:
            candidate["text"] = text

        if ref_audio:
            candidate["ref_audio"] = ref_audio
        elif voice is not None:
            candidate["voice"] = voice

        candidate["denoise"] = opts.denoise
        candidate["use_ref_codes"] = opts.use_ref_codes
        candidate["apply_watermark"] = APPLY_WATERMARK if opts.apply_watermark is None else opts.apply_watermark

        if opts.temperature is not None:
            candidate["temperature"] = opts.temperature
        if opts.top_k is not None:
            candidate["top_k"] = opts.top_k
        if opts.top_p is not None:
            candidate["top_p"] = opts.top_p
        if opts.repetition_penalty is not None:
            candidate["repetition_penalty"] = opts.repetition_penalty
        if opts.repetition_window is not None:
            candidate["repetition_window"] = opts.repetition_window
        if opts.max_chars is not None:
            candidate["max_chars"] = opts.max_chars
        if opts.phoneme_dict:
            candidate["phoneme_dict"] = opts.phoneme_dict
        if opts.batch_size is not None:
            candidate["batch_size"] = opts.batch_size
        if opts.steps is not None:
            candidate["steps"] = opts.steps
        if opts.cfg is not None:
            candidate["cfg"] = opts.cfg
        if opts.sway is not None:
            candidate["sway"] = opts.sway
        if opts.seed is not None:
            candidate["seed"] = opts.seed
        if MODE != "v3turbo" or opts.speed != 1.0:
            candidate["speed"] = opts.speed

        return self._filter_kwargs_for_callable(fn, candidate)

    def synthesize_pcm(
        self,
        text: str,
        voice: Optional[dict[str, Any]] = None,
        speed: float = 1.0,
        ref_audio: Optional[str] = None,
    ) -> bytes:
        opts = InferenceOptions(speed=speed, sample_rate=self.sample_rate)
        return self.synthesize_pcm_advanced(text, voice=voice, ref_audio=ref_audio, options=opts)

    def synthesize_pcm_advanced(
        self,
        text: str,
        voice: Optional[dict[str, Any]] = None,
        ref_audio: Optional[str] = None,
        options: Optional[InferenceOptions] = None,
    ) -> bytes:
        opts = options or InferenceOptions(sample_rate=self.sample_rate)
        if ref_audio:
            audio = self._call_infer(text=text, ref_audio=ref_audio, options=opts)
        else:
            sdk_voice = self._resolve_sdk_voice(voice or resolve_voice(DEFAULT_VOICE))
            audio = self._call_infer(text=text, voice=sdk_voice, options=opts)
        return self._audio_to_pcm(audio, opts.sample_rate)

    def _call_infer(
        self,
        *,
        text: str,
        voice: Any = None,
        ref_audio: Optional[str] = None,
        options: InferenceOptions,
    ) -> Any:
        kwargs = self._build_infer_kwargs(
            self.tts.infer,
            text=text,
            voice=voice,
            ref_audio=ref_audio,
            options=options,
        )
        try:
            return self.tts.infer(**kwargs)
        except TypeError:
            # Minimal fallback for older/mocked SDK signatures
            if ref_audio:
                for fallback in (
                    {"text": text, "ref_audio": ref_audio, "speed": options.speed},
                    {"text": text, "ref_audio": ref_audio},
                ):
                    try:
                        return self.tts.infer(**fallback)
                    except TypeError:
                        continue
                return self.tts.infer(text, ref_audio=ref_audio)

            for fallback in (
                {"text": text, "voice": voice, "speed": options.speed},
                {"text": text, "voice": voice},
                {"text": text},
            ):
                try:
                    return self.tts.infer(**fallback)
                except TypeError:
                    continue
            return self.tts.infer(text)

    def synthesize_stream(
        self,
        text: str,
        voice: Optional[dict[str, Any]] = None,
        ref_audio: Optional[str] = None,
        options: Optional[InferenceOptions] = None,
    ) -> Iterator[bytes]:
        opts = options or InferenceOptions(sample_rate=self.sample_rate)
        if not hasattr(self.tts, "infer_stream"):
            pcm = self.synthesize_pcm_advanced(text, voice=voice, ref_audio=ref_audio, options=opts)
            chunk_bytes = max(2, int(opts.sample_rate * 0.1) * 2)
            for offset in range(0, len(pcm), chunk_bytes):
                yield pcm[offset : offset + chunk_bytes]
            return

        sdk_voice = None if ref_audio else self._resolve_sdk_voice(voice or resolve_voice(DEFAULT_VOICE))
        kwargs = self._build_infer_kwargs(
            self.tts.infer_stream,
            text=text,
            voice=sdk_voice,
            ref_audio=ref_audio,
            options=opts,
        )
        stream_gen = self.tts.infer_stream(**kwargs)
        resampler = StreamResampler(self.native_sample_rate, opts.sample_rate)
        try:
            for chunk in stream_gen:
                if chunk is None:
                    continue
                if isinstance(chunk, (bytes, bytearray)):
                    raw_bytes = bytes(chunk)
                    if raw_bytes.startswith(b"RIFF"):
                        yield wav_to_pcm_mono(raw_bytes, opts.sample_rate)
                    else:
                        if self.native_sample_rate != opts.sample_rate:
                            out = resampler(pcm16_to_float32(raw_bytes))
                            if out.size:
                                yield float32_to_pcm16(out)
                        else:
                            yield ensure_even_pcm(raw_bytes)
                    continue
                arr = np.asarray(chunk, dtype=np.float32)
                if arr.size == 0:
                    continue
                out = resampler(arr)
                if out.size:
                    yield float32_to_pcm16(out)
            tail = resampler(np.zeros(0, dtype=np.float32), last=True)
            if tail.size:
                yield float32_to_pcm16(tail)
        finally:
            resampler.close()
            close_fn = getattr(stream_gen, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def synthesize_batch(
        self,
        texts: list[str],
        voice: Optional[dict[str, Any]] = None,
        ref_audio: Optional[str] = None,
        options: Optional[InferenceOptions] = None,
    ) -> list[bytes]:
        opts = options or InferenceOptions(sample_rate=self.sample_rate)
        if not texts:
            return []
        if not hasattr(self.tts, "infer_batch"):
            return [
                self.synthesize_pcm_advanced(t, voice=voice, ref_audio=ref_audio, options=opts)
                for t in texts
            ]
        sdk_voice = None if ref_audio else self._resolve_sdk_voice(voice or resolve_voice(DEFAULT_VOICE))
        kwargs = self._build_infer_kwargs(
            self.tts.infer_batch,
            texts=texts,
            voice=sdk_voice,
            ref_audio=ref_audio,
            options=opts,
        )
        audios = self.tts.infer_batch(**kwargs)
        return [self._audio_to_pcm(audio, opts.sample_rate) for audio in audios]

    def _persist_sdk_voices(self) -> None:
        if hasattr(self.tts, "save_voices"):
            Path(CUSTOM_VOICES_PATH).parent.mkdir(parents=True, exist_ok=True)
            try:
                self.tts.save_voices(CUSTOM_VOICES_PATH)
            except TypeError:
                self.tts.save_voices()

    def enroll_voice(
        self,
        name: str,
        ref_audio: str,
        denoise: bool = True,
        description: str = "",
        persist: bool = True,
    ) -> dict[str, Any]:
        if not hasattr(self.tts, "add_voice"):
            raise HTTPException(status_code=501, detail="SDK vieneu hiện tại chưa hỗ trợ add_voice.")
        kwargs = self._filter_kwargs_for_callable(
            self.tts.add_voice,
            {"denoise": denoise, "description": description},
        )
        self.tts.add_voice(name, ref_audio, **kwargs)
        if persist:
            self._persist_sdk_voices()
        self._sdk_voice_ids_by_key = None
        return {
            "id": name,
            "name": name,
            "label": f"{name} — {description}" if description else name,
            "description": description,
            "source": "custom",
            "denoise": denoise,
            "persisted": persist,
        }

    def delete_voice(self, name: str, persist: bool = True) -> None:
        if not hasattr(self.tts, "remove_voice"):
            raise HTTPException(status_code=501, detail="SDK vieneu hiện tại chưa hỗ trợ remove_voice.")
        try:
            self.tts.remove_voice(name, save=persist)
        except TypeError:
            self.tts.remove_voice(name)
        if persist:
            self._persist_sdk_voices()
        self._sdk_voice_ids_by_key = None

    def denoise_audio(self, ref_audio: str) -> tuple[bytes, int]:
        if not hasattr(self.tts, "denoise"):
            raise HTTPException(status_code=501, detail="SDK vieneu hiện tại chưa hỗ trợ denoise.")
        result = self.tts.denoise(ref_audio)
        if isinstance(result, tuple) and len(result) == 2:
            wav, sr = result
            return pcm_to_wav(array_to_pcm16(wav), int(sr)), int(sr)
        if isinstance(result, (bytes, bytearray)):
            raw = bytes(result)
            return (raw if raw.startswith(b"RIFF") else pcm_to_wav(raw, 44100)), 44100
        return pcm_to_wav(array_to_pcm16(result), 44100), 44100

    def _resolve_sdk_voice(self, voice: dict[str, Any]) -> Any:
        sdk_voice = voice.get("sdk_voice") or voice.get("label") or voice["name"]
        if not hasattr(self.tts, "get_preset_voice"):
            return sdk_voice

        voice_id = self._find_sdk_voice_id(voice, sdk_voice)
        try:
            return self.tts.get_preset_voice(voice_id)
        except Exception as exc:
            raise RuntimeError(f"Không lấy được preset voice từ VieNeu SDK: {sdk_voice}") from exc

    def _find_sdk_voice_id(self, voice: dict[str, Any], sdk_voice: str) -> Optional[str]:
        voice_ids = self._sdk_voice_ids()
        candidates = [
            sdk_voice,
            voice.get("label", ""),
            voice.get("name", ""),
            voice.get("id", ""),
            *voice.get("aliases", []),
        ]
        for candidate in candidates:
            key = normalize_voice_key(candidate)
            if key in voice_ids:
                return voice_ids[key]
        for candidate in candidates:
            key = normalize_voice_key(candidate)
            for sdk_key, voice_id in voice_ids.items():
                if key and (key in sdk_key or sdk_key in key):
                    return voice_id
        return sdk_voice

    def _sdk_voice_ids(self) -> dict[str, str]:
        if self._sdk_voice_ids_by_key is not None:
            return self._sdk_voice_ids_by_key
        voice_ids: dict[str, str] = {}
        if hasattr(self.tts, "list_preset_voices"):
            try:
                for description, voice_id in self.tts.list_preset_voices():
                    voice_ids[normalize_voice_key(str(description))] = str(voice_id)
                    voice_ids[normalize_voice_key(str(voice_id))] = str(voice_id)
            except Exception:
                pass
        self._sdk_voice_ids_by_key = voice_ids
        return voice_ids

    def _audio_to_pcm(self, audio: Any, target_sample_rate: int) -> bytes:
        if isinstance(audio, np.ndarray):
            raw_arr = np.asarray(audio)
            if (
                raw_arr.dtype.kind == "i"
                and raw_arr.dtype.itemsize == 2
                and raw_arr.ndim == 1
                and self.native_sample_rate == target_sample_rate
            ):
                return ensure_even_pcm(np.ascontiguousarray(raw_arr, dtype="<i2").tobytes())
            if raw_arr.dtype.kind == "i":
                scale = 2147483648.0 if raw_arr.dtype.itemsize >= 4 else 32768.0
                arr = raw_arr.astype(np.float32) / scale
            elif raw_arr.dtype.kind == "u":
                arr = (raw_arr.astype(np.float32) - 128.0) / 128.0
            else:
                arr = np.asarray(raw_arr, dtype=np.float32)
            if self.native_sample_rate != target_sample_rate:
                arr = resample_float32(arr, self.native_sample_rate, target_sample_rate)
            return ensure_even_pcm(float32_to_pcm16(arr))
        wav_bytes = self._audio_to_wav_bytes(audio)
        return wav_to_pcm_mono(wav_bytes, target_sample_rate)

    def _audio_to_wav_bytes(self, audio: Any) -> bytes:
        if isinstance(audio, bytes):
            return audio
        if isinstance(audio, bytearray):
            return bytes(audio)
        if isinstance(audio, tuple) and len(audio) == 2:
            sample_rate, data = audio
            return pcm_to_wav(array_to_pcm16(data), int(sample_rate))

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            self.tts.save(audio, tmp_path)
            return Path(tmp_path).read_bytes()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Resource Sampler
# ---------------------------------------------------------------------------

@dataclass
class _MetricAccumulator:
    count: int = 0
    total: float = 0.0
    max_val: float = 0.0
    start: Optional[float] = None
    end: float = 0.0

    def record(self, value: float) -> None:
        self.total += value
        self.count += 1
        if value > self.max_val:
            self.max_val = value
        if self.start is None:
            self.start = value
        self.end = value

    def avg(self) -> float:
        return (self.total / self.count) if self.count else 0.0

    def avg_or_none(self) -> Optional[float]:
        return (self.total / self.count) if self.count else None

    def max_or_none(self) -> Optional[float]:
        return self.max_val if self.count else None

    def end_or_none(self) -> Optional[float]:
        return self.end if self.count else None


class ResourceSampler:
    def __init__(self) -> None:
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self._cpu = _MetricAccumulator()
        self._ram = _MetricAccumulator()
        self._gpu = _MetricAccumulator()
        self._vram = _MetricAccumulator()
        self.gpu_name: Optional[str] = None
        self.process = None
        try:
            import psutil

            self.process = psutil.Process(os.getpid())
            self.process.cpu_percent(interval=None)
        except Exception:
            self.process = None

    def start(self) -> None:
        self._sample(include_gpu=True)
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self) -> dict[str, Any]:
        self.running = False
        if self.thread:
            self.thread.join(timeout=1)
        self._sample(include_gpu=True)
        return {
            "cpu_percent_avg": self._cpu.avg(),
            "cpu_percent_max": self._cpu.max_val,
            "ram_mb_start": self._ram.start if self._ram.start is not None else 0.0,
            "ram_mb_peak": self._ram.max_val,
            "ram_mb_end": self._ram.end,
            "gpu_name": self.gpu_name,
            "gpu_util_avg": self._gpu.avg_or_none(),
            "gpu_util_max": self._gpu.max_or_none(),
            "vram_mb_start": self._vram.start,
            "vram_mb_peak": self._vram.max_or_none(),
            "vram_mb_end": self._vram.end_or_none(),
        }

    def _loop(self) -> None:
        tick = 0
        while self.running:
            time.sleep(0.1)
            if not self.running:
                break
            tick += 1
            self._sample(include_gpu=(tick % 5 == 0))

    def _sample(self, *, include_gpu: bool = True) -> None:
        if self.process:
            try:
                self._cpu.record(float(self.process.cpu_percent(interval=None)))
                self._ram.record(float(self.process.memory_info().rss / 1024 / 1024))
            except Exception:
                pass
        if include_gpu:
            gpu = sample_gpu_metrics()
            if gpu:
                self.gpu_name = gpu["name"]
                self._gpu.record(float(gpu["util"]))
                self._vram.record(float(gpu["vram"]))


# ---------------------------------------------------------------------------
# Voice Registry, Phoneme Dict & Validation Helpers
# ---------------------------------------------------------------------------

def load_voices() -> list[dict[str, Any]]:
    voices_data = json.loads(VOICE_PATH.read_text(encoding="utf-8"))
    for entry in voices_data:
        entry.setdefault("source", "preset")
    return voices_data


VOICES = load_voices()


def require_auth(authorization: Optional[str]) -> None:
    if not API_KEY:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Token bearer không hợp lệ")
    token = authorization[len("Bearer "):]
    if not secrets.compare_digest(token, API_KEY):
        raise HTTPException(status_code=401, detail="Token bearer không hợp lệ")


def normalize_voice_key(value: str) -> str:
    return " ".join(value.casefold().replace("_", " ").split())


def _build_builtin_voice_index(voices_list: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for voice in voices_list:
        for candidate in (voice.get("id", ""), voice.get("name", ""), voice.get("label", ""), *voice.get("aliases", [])):
            if candidate:
                index.setdefault(normalize_voice_key(candidate), voice)
    return index


_BUILTIN_VOICE_INDEX: dict[str, dict[str, Any]] = _build_builtin_voice_index(VOICES)


def is_builtin_voice(name: str) -> bool:
    return normalize_voice_key(name) in _BUILTIN_VOICE_INDEX


def all_voices() -> list[dict[str, Any]]:
    with registry_lock:
        return [*VOICES, *custom_voices.values()]


def resolve_voice(value: Optional[str]) -> dict[str, Any]:
    requested = value or DEFAULT_VOICE
    needle = normalize_voice_key(requested)
    exact_builtin = _BUILTIN_VOICE_INDEX.get(needle)
    if exact_builtin is not None:
        return exact_builtin
    with registry_lock:
        custom_pool = list(custom_voices.values())
    for voice in custom_pool:
        candidates = [
            voice.get("id", ""),
            voice.get("name", ""),
            voice.get("label", ""),
            *voice.get("aliases", []),
        ]
        if any(candidate and normalize_voice_key(candidate) == needle for candidate in candidates):
            return voice
    for voice in [*VOICES, *custom_pool]:
        candidates = [voice.get("name", ""), voice.get("label", ""), *voice.get("aliases", [])]
        if any(candidate and needle in normalize_voice_key(candidate) for candidate in candidates):
            return voice
    raise HTTPException(status_code=400, detail=f"Voice không hợp lệ: {requested}")


def merge_phoneme_dict(request_dict: Optional[dict[str, str]]) -> Optional[dict[str, str]]:
    with registry_lock:
        merged: dict[str, str] = dict(server_phoneme_dict) if server_phoneme_dict else {}
    if request_dict:
        for k, v in request_dict.items():
            key = str(k).strip()
            val = str(v).strip()
            if key and val:
                merged[key] = val
    return merged or None


def get_engine() -> TTSEngine:
    global engine
    if engine is None:
        engine = FakeEngine(sample_rate=SAMPLE_RATE) if USE_FAKE_ENGINE else VieNeuEngine()
    return engine


def validate_text(text: str) -> str:
    """Normalize whitespace per line while preserving paragraph newlines for natural pauses."""
    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    normalized_lines: list[str] = []
    blank_run = 0
    for line in raw_lines:
        collapsed = " ".join(line.split())
        if not collapsed:
            if normalized_lines and blank_run == 0:
                normalized_lines.append("")
                blank_run = 1
        else:
            normalized_lines.append(collapsed)
            blank_run = 0
    while normalized_lines and not normalized_lines[-1]:
        normalized_lines.pop()
    cleaned = "\n".join(normalized_lines)
    if not cleaned:
        raise HTTPException(status_code=400, detail="Text không được rỗng")
    max_chars = int(os.getenv("VIENEU_MAX_CHARS", str(MAX_CHARS_DEFAULT)))
    if len(cleaned) > max_chars:
        raise HTTPException(status_code=413, detail="Text quá dài")
    return cleaned


def validate_format(value: str) -> str:
    fmt = value.lower()
    if fmt not in {"pcm", "wav"}:
        raise HTTPException(status_code=400, detail="Format chỉ hỗ trợ pcm hoặc wav")
    return fmt


def validate_sample_rate(value: Optional[int]) -> int:
    if value is None:
        return SAMPLE_RATE
    if value not in SUPPORTED_SAMPLE_RATES:
        raise HTTPException(
            status_code=400,
            detail=f"sample_rate chỉ hỗ trợ {SUPPORTED_SAMPLE_RATES}",
        )
    return value


def validate_stream_format(value: str) -> str:
    fmt = value.lower()
    if fmt not in {"audio", "sse"}:
        raise HTTPException(status_code=400, detail="stream_format chỉ hỗ trợ 'audio' hoặc 'sse'")
    return fmt


def _validate_base64_size(ref_audio_base64: str) -> str:
    clean_b64 = (
        ref_audio_base64.split(",", 1)[-1]
        if ref_audio_base64.startswith("data:")
        else ref_audio_base64
    )
    max_b64_len = ((MAX_UPLOAD_BYTES + 2) // 3) * 4
    if len(clean_b64) > max_b64_len:
        if len(clean_b64) > int(max_b64_len * 1.1):
            raise HTTPException(status_code=413, detail="Audio mẫu vượt quá giới hạn dung lượng.")
        stripped_len = len(clean_b64) - clean_b64.count("\n") - clean_b64.count("\r") - clean_b64.count(" ")
        if stripped_len > max_b64_len:
            raise HTTPException(status_code=413, detail="Audio mẫu vượt quá giới hạn dung lượng.")
    return clean_b64


def _extract_reference_audio(
    ref_audio: Optional[str] = None,
    ref_audio_base64: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Resolve reference audio from either a file path or base64 string.

    Returns (effective_path, temp_file_to_cleanup).
    """
    if ref_audio_base64:
        clean_b64 = _validate_base64_size(ref_audio_base64)
        try:
            audio_data = base64.b64decode(clean_b64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"ref_audio_base64 không hợp lệ: {exc}") from exc
        if len(audio_data) > MAX_UPLOAD_BYTES:
            del audio_data
            raise HTTPException(status_code=413, detail="Audio mẫu vượt quá giới hạn dung lượng.")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_data)
            del audio_data
            return tmp.name, tmp.name
    if ref_audio:
        if ALLOWED_REF_DIR:
            try:
                allowed_root = Path(ALLOWED_REF_DIR).resolve()
                target_path = Path(ref_audio).resolve()
                if not target_path.is_relative_to(allowed_root):
                    raise HTTPException(
                        status_code=403,
                        detail="Đường dẫn ref_audio nằm ngoài thư mục được phép (VIENEU_ALLOWED_REF_DIR).",
                    )
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"ref_audio không hợp lệ: {exc}") from exc
        if os.path.isfile(ref_audio):
            return ref_audio, None
        raise HTTPException(status_code=400, detail=f"Không tìm thấy file ref_audio: {ref_audio}")
    return None, None


async def _parse_audio_upload_or_json(request: Request) -> tuple[dict[str, Any], Optional[str], Optional[str]]:
    """Parse either multipart/form-data (file upload) or JSON (ref_audio / ref_audio_base64)."""
    content_type = request.headers.get("content-type", "").lower()
    if "multipart/form-data" in content_type:
        try:
            form = await request.form()
        except (RuntimeError, AssertionError) as exc:
            raise HTTPException(
                status_code=501,
                detail="Upload multipart cần cài python-multipart; có thể gửi JSON với ref_audio_base64.",
            ) from exc
        try:
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="Thiếu trường file trong multipart form.")
            data = await upload.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                del data
                raise HTTPException(status_code=413, detail="Audio mẫu vượt quá giới hạn dung lượng.")
            ext = _CLIP_EXTS.get(os.path.splitext(getattr(upload, "filename", "") or "")[1].lower(), ".wav")
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                tmp.write(data)
                del data
                temp_path = tmp.name
            fields = {k: v for k, v in form.items() if k != "file"}
            return fields, temp_path, temp_path
        finally:
            close_form = getattr(form, "close", None)
            if callable(close_form):
                try:
                    await close_form()
                except Exception:
                    pass

    content_len_hdr = request.headers.get("content-length")
    if content_len_hdr:
        try:
            if int(content_len_hdr) > int(MAX_UPLOAD_BYTES * 1.4) + 65536:
                raise HTTPException(status_code=413, detail="Payload JSON vượt quá giới hạn dung lượng.")
        except ValueError:
            pass

    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Body JSON không hợp lệ.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Body JSON phải là object.")
    effective, temp_path = _extract_reference_audio(
        ref_audio=payload.get("ref_audio"),
        ref_audio_base64=payload.get("ref_audio_base64"),
    )
    if not effective:
        raise HTTPException(status_code=400, detail="Cần cung cấp file, ref_audio hoặc ref_audio_base64.")
    return payload, effective, temp_path


def _build_response_headers(
    *,
    request_id: str,
    sample_rate: int,
    speed: float,
    synthesis_ms: Optional[float] = None,
) -> dict[str, str]:
    headers = {
        "X-Request-Id": request_id,
        "X-Sample-Rate": str(sample_rate),
        "Cache-Control": "no-store",
    }
    if synthesis_ms is not None:
        headers["X-Synthesis-Ms"] = f"{synthesis_ms:.2f}"
    if MODE == "v3turbo" and abs(speed - 1.0) > 1e-6:
        headers["X-VieNeu-Ignored"] = "speed"
    return headers


# ---------------------------------------------------------------------------
# Synthesis Orchestration
# ---------------------------------------------------------------------------

def _synthesize_core(
    text: str,
    voice_name: Optional[str] = None,
    fmt: str = "wav",
    speed: float = 1.0,
    ref_audio: Optional[str] = None,
    ref_audio_base64: Optional[str] = None,
    options: Optional[InferenceOptions] = None,
) -> tuple[bytes, str, float, dict[str, Any]]:
    clean_text = validate_text(text)
    output_format = validate_format(fmt)
    opts = options or InferenceOptions(speed=speed, sample_rate=SAMPLE_RATE)

    effective_ref_audio, temp_ref_path = _extract_reference_audio(ref_audio, ref_audio_base64)
    if effective_ref_audio:
        voice_info = {"id": "custom_clone", "name": "Custom Clone", "label": "Custom Voice Clone"}
    else:
        voice_info = resolve_voice(voice_name)

    try:
        start = time.perf_counter()
        with engine_lock:
            engine_inst = get_engine()
            if effective_ref_audio:
                if opts.has_advanced_overrides(SAMPLE_RATE):
                    pcm = engine_inst.synthesize_pcm_advanced(
                        clean_text,
                        voice=voice_info,
                        ref_audio=effective_ref_audio,
                        options=opts,
                    )
                else:
                    pcm = engine_inst.synthesize_pcm(
                        clean_text,
                        voice=voice_info,
                        speed=opts.speed,
                        ref_audio=effective_ref_audio,
                    )
            elif opts.has_advanced_overrides(SAMPLE_RATE):
                pcm = engine_inst.synthesize_pcm_advanced(
                    clean_text,
                    voice=voice_info,
                    options=opts,
                )
            else:
                pcm = engine_inst.synthesize_pcm(clean_text, voice_info, opts.speed)
        synthesis_ms = (time.perf_counter() - start) * 1000
    finally:
        if temp_ref_path:
            try:
                os.unlink(temp_ref_path)
            except OSError:
                pass
        _maybe_reclaim_after_request(heavy=False)

    if output_format == "wav":
        return pcm_to_wav(pcm, opts.sample_rate), "audio/wav", synthesis_ms, voice_info
    return pcm, "audio/pcm", synthesis_ms, voice_info


def synthesize(
    text: str,
    voice_name: Optional[str] = None,
    fmt: str = "wav",
    speed: float = 1.0,
    ref_audio: Optional[str] = None,
    ref_audio_base64: Optional[str] = None,
    options: Optional[InferenceOptions] = None,
) -> tuple[bytes, str, float, dict[str, Any]]:
    with _admit_request():
        return _synthesize_core(
            text=text,
            voice_name=voice_name,
            fmt=fmt,
            speed=speed,
            ref_audio=ref_audio,
            ref_audio_base64=ref_audio_base64,
            options=options,
        )


class _GuardedStreamingResponse(StreamingResponse):
    """Ensures cleanup runs once even if the client aborts before body iteration starts."""

    def __init__(self, content: Any, *, on_finish: Callable[[], None], **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._on_finish = on_finish
        self._finished = False

    def _finish_once(self) -> None:
        if not self._finished:
            self._finished = True
            self._on_finish()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._finish_once()


def _safe_close_gen(gen_obj: Any) -> None:
    if gen_obj is None:
        return
    close_fn = getattr(gen_obj, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _stream_chunks_with_guard(
    text: str,
    voice_name: Optional[str],
    ref_audio: Optional[str],
    ref_audio_base64: Optional[str],
    options: InferenceOptions,
) -> tuple[Iterator[bytes], Callable[[], None]]:
    global active_streams, _last_activity_ts
    clean_text = validate_text(text)
    effective_ref_audio, temp_ref_path = _extract_reference_audio(ref_audio, ref_audio_base64)
    if effective_ref_audio:
        voice_info = {"id": "custom_clone", "name": "Custom Clone", "label": "Custom Voice Clone"}
    else:
        voice_info = resolve_voice(voice_name)

    with engine_lock:
        engine_inst = get_engine()
        concurrent = engine_inst.supports_concurrent_streaming()
        if concurrent and not stream_semaphore.acquire(blocking=False):
            if temp_ref_path:
                try:
                    os.unlink(temp_ref_path)
                except OSError:
                    pass
            raise HTTPException(
                status_code=429,
                detail=f"Đạt giới hạn luồng streaming đồng thời ({MAX_STREAMS}). Vui lòng thử lại sau.",
            )
        with active_streams_lock:
            active_streams += 1
        with stats_lock:
            _last_activity_ts = time.monotonic()

    cleanup_lock = threading.Lock()
    cancel_event = threading.Event()
    state: dict[str, Any] = {"cleaned": False, "in_step": False, "inner_gen": None}

    def _release_resources(gen_to_close: Any) -> None:
        global active_streams
        try:
            _safe_close_gen(gen_to_close)
        finally:
            try:
                with active_streams_lock:
                    active_streams = max(0, active_streams - 1)
            finally:
                try:
                    if concurrent:
                        stream_semaphore.release()
                finally:
                    if temp_ref_path:
                        try:
                            os.unlink(temp_ref_path)
                        except OSError:
                            pass
                    _maybe_reclaim_after_request(heavy=False)

    def cleanup() -> None:
        cancel_event.set()
        with cleanup_lock:
            if state["cleaned"] or state["in_step"]:
                return
            state["cleaned"] = True
            gen_to_close = state["inner_gen"]
            state["inner_gen"] = None
        _release_resources(gen_to_close)

    def _drive_stream(inner_gen: Iterator[bytes]) -> Iterator[bytes]:
        while True:
            if cancel_event.is_set():
                break
            try:
                chunk = next(inner_gen)
            except StopIteration:
                break
            with cleanup_lock:
                if cancel_event.is_set():
                    break
                state["in_step"] = False
            yield chunk
            with cleanup_lock:
                if state["cleaned"] or cancel_event.is_set():
                    break
                state["in_step"] = True

    def _iterator() -> Iterator[bytes]:
        inner_gen: Optional[Iterator[bytes]] = None
        should_release = False
        try:
            with cleanup_lock:
                if state["cleaned"] or cancel_event.is_set():
                    return
                state["in_step"] = True
            if concurrent:
                inner_gen = engine_inst.synthesize_stream(
                    clean_text,
                    voice=voice_info,
                    ref_audio=effective_ref_audio,
                    options=options,
                )
                with cleanup_lock:
                    state["inner_gen"] = inner_gen
                yield from _drive_stream(inner_gen)
            else:
                with engine_lock:
                    if not cancel_event.is_set():
                        inner_gen = engine_inst.synthesize_stream(
                            clean_text,
                            voice=voice_info,
                            ref_audio=effective_ref_audio,
                            options=options,
                        )
                        with cleanup_lock:
                            state["inner_gen"] = inner_gen
                        yield from _drive_stream(inner_gen)
        finally:
            _safe_close_gen(inner_gen)
            with cleanup_lock:
                state["in_step"] = False
                state["inner_gen"] = None
                if not state["cleaned"]:
                    state["cleaned"] = True
                    should_release = True
            if should_release:
                _release_resources(None)

    return _iterator(), cleanup


# ---------------------------------------------------------------------------
# Metrics & Benchmark
# ---------------------------------------------------------------------------

def audio_duration_sec(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> float:
    return len(pcm) / (sample_rate * 2)


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


class _GpuProbeBackend(str, Enum):
    NVIDIA = "nvidia"
    ROCM = "rocm"
    NONE = "none"


_GPU_PROBE_BACKEND: Optional[_GpuProbeBackend] = None
_GPU_PROBE_LOCK = threading.Lock()


def _detect_gpu_probe_backend() -> _GpuProbeBackend:
    global _GPU_PROBE_BACKEND
    if _GPU_PROBE_BACKEND is not None:
        return _GPU_PROBE_BACKEND
    with _GPU_PROBE_LOCK:
        if _GPU_PROBE_BACKEND is not None:
            return _GPU_PROBE_BACKEND
        if shutil.which("nvidia-smi"):
            _GPU_PROBE_BACKEND = _GpuProbeBackend.NVIDIA
        elif Path("/opt/rocm/bin/rocm-smi").exists() or shutil.which("rocm-smi"):
            _GPU_PROBE_BACKEND = _GpuProbeBackend.ROCM
        else:
            _GPU_PROBE_BACKEND = _GpuProbeBackend.NONE
        return _GPU_PROBE_BACKEND


def sample_gpu_metrics() -> Optional[dict[str, Any]]:
    backend = _detect_gpu_probe_backend()
    if backend is _GpuProbeBackend.NONE:
        return None
    if backend is _GpuProbeBackend.NVIDIA:
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1,
            )
            first = output.strip().splitlines()[0] if output.strip() else ""
            if first:
                parts = [part.strip() for part in first.split(",")]
                if len(parts) >= 3:
                    return {"name": parts[0], "util": float(parts[1]), "vram": float(parts[2])}
        except Exception:
            pass
        return None

    try:
        rocm_cmd = "/opt/rocm/bin/rocm-smi" if Path("/opt/rocm/bin/rocm-smi").exists() else "rocm-smi"
        output = subprocess.check_output(
            [rocm_cmd, "--showuse", "--showmeminfo", "vram", "--json"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=1,
        )
        data = json.loads(output)
        card = next(iter(data.values()))
        util = float(card.get("GPU use (%)", 0))
        vram_bytes = float(card.get("VRAM Total Used Memory (B)", 0))
        return {"name": "AMD Radeon GPU (ROCm)", "util": util, "vram": round(vram_bytes / (1024 * 1024), 1)}
    except Exception:
        pass

    return None


sample_nvidia_gpu = sample_gpu_metrics


def benchmark_cases(request: BenchmarkRequest) -> list[str]:
    if request.text:
        return [request.text]
    if request.texts:
        return request.texts
    return [
        "Xin chào, tôi là trợ lý giọng nói Xiaozhi.",
        "Hôm nay hệ thống sẽ kiểm tra tốc độ tổng hợp giọng nói tiếng Việt với một câu dài hơn để đo realtime factor chính xác hơn.",
        "Xiaozhi có thể nói tiếng Việt và English trong cùng một câu để kiểm tra code-switching.",
    ]


def run_benchmark(request: BenchmarkRequest) -> dict[str, Any]:
    global last_benchmark
    target_rate = validate_sample_rate(request.sample_rate)
    with _admit_request():
        cold_start_ms = None
        if request.cold_start:
            with engine_lock:
                _unload_engine_locked()
                cold_start = time.perf_counter()
                get_engine()
                cold_start_ms = (time.perf_counter() - cold_start) * 1000

        sampler = ResourceSampler()
        sampler.start()
        cases = []
        first_latency: Optional[float] = None
        opts = InferenceOptions(speed=request.speed, sample_rate=target_rate)
        for index, text in enumerate(benchmark_cases(request)):
            total_start = time.perf_counter()
            pcm, _media_type, synthesis_ms, voice = _synthesize_core(
                text, request.voice, "pcm", request.speed, options=opts
            )
            total_latency_ms = (time.perf_counter() - total_start) * 1000
            if index == 0:
                first_latency = total_latency_ms
            duration = audio_duration_sec(pcm, target_rate)
            cases.append(
                {
                    "text": text,
                    "voice": voice["label"],
                    "chars": len(text),
                    "audio_bytes": len(pcm),
                    "audio_duration_sec": duration,
                    "synthesis_ms": synthesis_ms,
                    "total_latency_ms": total_latency_ms,
                    "realtime_factor": (total_latency_ms / 1000) / duration if duration else None,
                    "chars_per_sec": len(text) / (total_latency_ms / 1000) if total_latency_ms else 0.0,
                }
            )
        resources = sampler.stop()
    result = {
        "model": MODEL_ID,
        "device": DEVICE,
        "fake_engine": USE_FAKE_ENGINE,
        "sample_rate": target_rate,
        "default_voice": DEFAULT_VOICE,
        "cold_start_ms": cold_start_ms,
        "first_request_latency_ms": first_latency,
        "total_latency_ms": sum(case["total_latency_ms"] for case in cases),
        "cases": cases,
        "resources": resources,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
        BENCHMARK_LATEST_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        result["benchmark_write_error"] = str(exc)
    last_benchmark = result
    return result


# ---------------------------------------------------------------------------
# FastAPI Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def webui_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="WebUI chưa được cài đặt.")
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


@app.get("/health")
async def health() -> dict[str, Any]:
    with active_streams_lock:
        current_streams = active_streams
    with pending_lock:
        current_pending = pending_requests
    with stats_lock:
        req_count = total_requests
        trim_count = memory_trims
    eng = engine
    native_rate = eng.native_sample_rate if eng is not None else (48000 if MODE == "v3turbo" else SAMPLE_RATE)
    with registry_lock:
        custom_count = len(custom_voices)
    return {
        "status": "ok",
        "model": MODEL_ID,
        "mode": MODE,
        "backend": BACKEND,
        "precision": PRECISION,
        "device": DEVICE,
        "n_gpu_layers": N_GPU_LAYERS,
        "threads": THREADS,
        "n_ctx": N_CTX,
        "max_batch_size": MAX_BATCH_SIZE,
        "max_streams": MAX_STREAMS,
        "max_pending_requests": MAX_PENDING_REQUESTS,
        "pending_requests": current_pending,
        "apply_watermark": APPLY_WATERMARK,
        "sample_rate": SAMPLE_RATE,
        "native_sample_rate": native_rate,
        "default_voice": DEFAULT_VOICE,
        "loaded": eng is not None,
        "custom_voices_count": custom_count,
        "active_streams": current_streams,
        "memory_rss_mb": _get_process_rss_mb(),
        "total_requests": req_count,
        "memory_trims": trim_count,
        "voices": [voice["name"] for voice in all_voices()],
    }


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    eng = engine
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": 0,
                "owned_by": "vieneu",
                "mode": MODE,
                "backend": BACKEND,
                "precision": PRECISION,
                "sample_rate": SAMPLE_RATE,
                "native_sample_rate": eng.native_sample_rate if eng is not None else 48000,
                "sample_rates": list(SUPPORTED_SAMPLE_RATES),
                "response_formats": ["wav", "pcm"],
                "stream_formats": ["audio", "sse"],
                "max_batch_size": MAX_BATCH_SIZE,
                "max_streams": MAX_STREAMS,
                "emotion_tags": EMOTION_TAGS,
                "capabilities": {
                    "streaming": True,
                    "sse_streaming": True,
                    "batching": True,
                    "conversation": True,
                    "voice_cloning": True,
                    "voice_enrollment": True,
                    "denoise": True,
                    "phoneme_dict": True,
                    "emotion_cues": True,
                    "bilingual_code_switching": True,
                },
            }
        ],
    }


@app.get("/v1/voices")
async def voices() -> dict[str, Any]:
    return {"object": "list", "data": all_voices()}


@app.post("/v1/voices", status_code=201)
async def create_voice(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    require_auth(authorization)
    with _admit_request():
        fields, audio_path, temp_path = await _parse_audio_upload_or_json(request)
        try:
            name = str(fields.get("name", "")).strip()
            if not _VOICE_NAME_RE.fullmatch(name):
                raise HTTPException(
                    status_code=400,
                    detail="Tên giọng không hợp lệ (1-64 ký tự chữ/số/khoảng trắng/'.'/'-'/'_').",
                )
            if is_builtin_voice(name):
                raise HTTPException(status_code=409, detail=f"'{name}' là giọng preset có sẵn, hãy chọn tên khác.")

            with registry_lock:
                if name not in custom_voices and len(custom_voices) >= MAX_CUSTOM_VOICES:
                    raise HTTPException(
                        status_code=429,
                        detail=f"Đã đạt giới hạn giọng custom tối đa ({MAX_CUSTOM_VOICES}).",
                    )

            description = str(fields.get("description", "")).strip()
            if len(description) > 128 or re.search(r"[\x00-\x1f\x7f]", description):
                raise HTTPException(status_code=400, detail="Mô tả giọng tối đa 128 ký tự và không chứa ký tự điều khiển.")

            raw_denoise = fields.get("denoise", True)
            denoise = (
                raw_denoise.lower() in {"1", "true", "yes", "on"}
                if isinstance(raw_denoise, str)
                else bool(raw_denoise)
            )
            raw_persist = fields.get("persist", True)
            persist = (
                raw_persist.lower() in {"1", "true", "yes", "on"}
                if isinstance(raw_persist, str)
                else bool(raw_persist)
            )

            def _enroll_sync() -> dict[str, Any]:
                with engine_lock:
                    engine_inst = get_engine()
                    return engine_inst.enroll_voice(
                        name=name,
                        ref_audio=audio_path or "",
                        denoise=denoise,
                        description=description,
                        persist=persist,
                    )

            entry = await run_in_threadpool(_enroll_sync)
            voice_record = {
                **entry,
                "aliases": [name, normalize_voice_key(name)],
            }
            overflow = False
            with registry_lock:
                if name not in custom_voices and len(custom_voices) >= MAX_CUSTOM_VOICES:
                    overflow = True
                else:
                    custom_voices[name] = voice_record
                    if persist:
                        _save_custom_voices_meta(custom_voices)
            if overflow:
                def _rollback_sync() -> None:
                    with engine_lock:
                        engine_inst = get_engine()
                        engine_inst.delete_voice(name, persist=persist)

                try:
                    await run_in_threadpool(_rollback_sync)
                except Exception:
                    pass
                raise HTTPException(
                    status_code=429,
                    detail=f"Đã đạt giới hạn giọng custom tối đa ({MAX_CUSTOM_VOICES}).",
                )
            return voice_record
        finally:
            if temp_path:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
            await run_in_threadpool(lambda: _maybe_reclaim_after_request(heavy=True))


@app.delete("/v1/voices/{voice_name}")
def remove_voice(
    voice_name: str,
    persist: bool = True,
    authorization: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    require_auth(authorization)
    if is_builtin_voice(voice_name):
        raise HTTPException(status_code=400, detail=f"Không thể xóa giọng preset mặc định: {voice_name}")

    needle = normalize_voice_key(voice_name)
    with registry_lock:
        target_key = next((k for k in custom_voices if normalize_voice_key(k) == needle), None)
    if target_key is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy giọng custom: {voice_name}")

    with engine_lock:
        engine_inst = get_engine()
        engine_inst.delete_voice(target_key, persist=persist)
    with registry_lock:
        custom_voices.pop(target_key, None)
        if persist:
            _save_custom_voices_meta(custom_voices)
    return {"deleted": True, "name": target_key}


@app.post("/v1/audio/speech")
def openai_speech(request: SpeechRequest, authorization: Optional[str] = Header(default=None)) -> Response:
    require_auth(authorization)
    fmt = validate_format(request.response_format)
    stream_fmt = validate_stream_format(request.stream_format)
    options = InferenceOptions.from_request(request, speed=request.speed)
    request_id = f"spk-{uuid.uuid4().hex[:8]}"

    if request.stream or stream_fmt == "sse":
        pcm_chunks, cleanup = _stream_chunks_with_guard(
            text=request.input,
            voice_name=request.voice,
            ref_audio=request.ref_audio,
            ref_audio_base64=request.ref_audio_base64,
            options=options,
        )
        headers = _build_response_headers(
            request_id=request_id,
            sample_rate=options.sample_rate,
            speed=request.speed,
        )
        if stream_fmt == "sse":
            return _GuardedStreamingResponse(
                _sse_stream_body(pcm_chunks, fmt, options.sample_rate),
                on_finish=cleanup,
                media_type="text/event-stream",
                headers=headers,
            )
        media_type = "audio/wav" if fmt == "wav" else "audio/pcm"
        return _GuardedStreamingResponse(
            _audio_stream_body(pcm_chunks, fmt, options.sample_rate),
            on_finish=cleanup,
            media_type=media_type,
            headers=headers,
        )

    content, media_type, synthesis_ms, _voice = synthesize(
        text=request.input,
        voice_name=request.voice,
        fmt=fmt,
        speed=request.speed,
        ref_audio=request.ref_audio,
        ref_audio_base64=request.ref_audio_base64,
        options=options,
    )
    headers = _build_response_headers(
        request_id=request_id,
        sample_rate=options.sample_rate,
        speed=request.speed,
        synthesis_ms=synthesis_ms,
    )
    return Response(content=content, media_type=media_type, headers=headers)


@app.post("/tts")
def index_stream_tts(request: IndexStreamRequest, authorization: Optional[str] = Header(default=None)) -> Response:
    require_auth(authorization)
    fmt = validate_format(request.format)
    options = InferenceOptions.from_request(request, speed=request.speed)
    request_id = f"tts-{uuid.uuid4().hex[:8]}"

    if request.stream:
        pcm_chunks, cleanup = _stream_chunks_with_guard(
            text=request.text,
            voice_name=request.character,
            ref_audio=request.ref_audio,
            ref_audio_base64=request.ref_audio_base64,
            options=options,
        )
        headers = _build_response_headers(
            request_id=request_id,
            sample_rate=options.sample_rate,
            speed=request.speed,
        )
        media_type = "audio/wav" if fmt == "wav" else "audio/pcm"
        return _GuardedStreamingResponse(
            _audio_stream_body(pcm_chunks, fmt, options.sample_rate),
            on_finish=cleanup,
            media_type=media_type,
            headers=headers,
        )

    content, media_type, synthesis_ms, _voice = synthesize(
        text=request.text,
        voice_name=request.character,
        fmt=fmt,
        speed=request.speed,
        ref_audio=request.ref_audio,
        ref_audio_base64=request.ref_audio_base64,
        options=options,
    )
    headers = _build_response_headers(
        request_id=request_id,
        sample_rate=options.sample_rate,
        speed=request.speed,
        synthesis_ms=synthesis_ms,
    )
    return Response(content=content, media_type=media_type, headers=headers)


@app.post("/v1/audio/speech/batch")
def batch_speech(request: BatchSpeechRequest, authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    require_auth(authorization)
    fmt = validate_format(request.response_format)
    cleaned_texts = [validate_text(text) for text in request.inputs]
    if sum(len(t) for t in cleaned_texts) > MAX_BATCH_TOTAL_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Tổng số ký tự batch vượt quá giới hạn ({MAX_BATCH_TOTAL_CHARS}).",
        )
    clamped_bs = min(request.batch_size, MAX_BATCH_SIZE) if request.batch_size is not None else None
    options = InferenceOptions.from_request(
        request,
        speed=request.speed,
        batch_size=clamped_bs,
    )

    with _admit_request():
        temp_ref_path: Optional[str] = None
        try:
            effective_ref_audio, temp_ref_path = _extract_reference_audio(
                request.ref_audio,
                request.ref_audio_base64,
            )
            if effective_ref_audio:
                voice_info = {"id": "custom_clone", "name": "Custom Clone", "label": "Custom Voice Clone"}
            else:
                voice_info = resolve_voice(request.voice)

            start = time.perf_counter()
            with engine_lock:
                engine_inst = get_engine()
                pcm_list = engine_inst.synthesize_batch(
                    cleaned_texts,
                    voice=voice_info,
                    ref_audio=effective_ref_audio,
                    options=options,
                )
                engine_inst.trim_caches()
            synthesis_ms = (time.perf_counter() - start) * 1000

            items: list[dict[str, Any]] = []
            total_duration = 0.0
            for idx, txt in enumerate(cleaned_texts):
                pcm = pcm_list[idx]
                pcm_list[idx] = b""
                duration = audio_duration_sec(pcm, options.sample_rate)
                total_duration += duration
                payload_bytes = pcm_to_wav(pcm, options.sample_rate) if fmt == "wav" else pcm
                del pcm
                items.append(
                    {
                        "index": idx,
                        "text": txt,
                        "audio_base64": base64.b64encode(payload_bytes).decode("ascii"),
                        "audio_bytes": len(payload_bytes),
                        "audio_duration_sec": duration,
                    }
                )
                del payload_bytes
            del pcm_list

            return {
                "model": MODEL_ID,
                "voice": voice_info["label"],
                "sample_rate": options.sample_rate,
                "format": fmt,
                "count": len(items),
                "synthesis_ms": synthesis_ms,
                "total_audio_duration_sec": total_duration,
                "realtime_factor": (synthesis_ms / 1000.0) / total_duration if total_duration else None,
                "items": items,
            }
        finally:
            if temp_ref_path:
                try:
                    os.unlink(temp_ref_path)
                except OSError:
                    pass
            _maybe_reclaim_after_request(heavy=True)


@app.post("/v1/audio/conversation")
def conversation_speech(
    request: ConversationRequest,
    authorization: Optional[str] = Header(default=None),
) -> Response:
    require_auth(authorization)
    fmt = validate_format(request.response_format)
    clamped_bs = min(request.batch_size, MAX_BATCH_SIZE) if request.batch_size is not None else None
    options = InferenceOptions.from_request(request, batch_size=clamped_bs)

    with _admit_request():
        prepared_turns: list[dict[str, Any]] = []
        temp_paths: list[str] = []
        ref_b64_cache: dict[str, str] = {}
        total_chars = 0
        total_ref_bytes = 0
        max_conv_ref_bytes = MAX_UPLOAD_BYTES * 2
        try:
            for idx, turn in enumerate(request.turns):
                cleaned_text = validate_text(turn.text)
                total_chars += len(cleaned_text)
                if total_chars > MAX_BATCH_TOTAL_CHARS:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Tổng số ký tự hội thoại vượt quá giới hạn ({MAX_BATCH_TOTAL_CHARS}).",
                    )

                if turn.ref_audio_base64:
                    clean_b64 = _validate_base64_size(turn.ref_audio_base64)
                    digest = hashlib.sha256(clean_b64.encode("ascii", errors="ignore")).hexdigest()
                    cached_path = ref_b64_cache.get(digest)
                    if cached_path is not None:
                        eff_ref, tmp_ref = cached_path, None
                    else:
                        eff_ref, tmp_ref = _extract_reference_audio(None, turn.ref_audio_base64)
                        if tmp_ref:
                            temp_paths.append(tmp_ref)
                            total_ref_bytes += os.path.getsize(tmp_ref)
                            if total_ref_bytes > max_conv_ref_bytes:
                                raise HTTPException(
                                    status_code=413,
                                    detail="Tổng dung lượng audio mẫu hội thoại vượt quá giới hạn.",
                                )
                        if eff_ref:
                            ref_b64_cache[digest] = eff_ref
                else:
                    eff_ref, tmp_ref = _extract_reference_audio(turn.ref_audio, None)
                    if tmp_ref:
                        temp_paths.append(tmp_ref)

                if eff_ref:
                    voice_info = {"id": f"turn_clone_{idx}", "name": "Custom Clone", "label": "Custom Voice Clone"}
                    speaker_key = ("ref", eff_ref)
                else:
                    voice_info = resolve_voice(turn.voice or turn.character)
                    speaker_key = ("voice", voice_info["id"])
                pause_ms = request.default_pause_ms if turn.pause_ms is None else turn.pause_ms
                prepared_turns.append(
                    {
                        "index": idx,
                        "text": cleaned_text,
                        "voice": voice_info,
                        "ref_audio": eff_ref,
                        "speaker_key": speaker_key,
                        "pause_ms": pause_ms,
                    }
                )

            turn_pcms: list[bytes] = [b""] * len(prepared_turns)
            # Group non-clone turns by speaker so GPU batching accelerates repeated speakers while preserving order.
            speaker_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for item in prepared_turns:
                speaker_groups.setdefault(item["speaker_key"], []).append(item)

            start = time.perf_counter()
            with engine_lock:
                engine_inst = get_engine()
                for (kind, _key), group in speaker_groups.items():
                    if kind == "voice" and len(group) > 1:
                        pcms = engine_inst.synthesize_batch(
                            [item["text"] for item in group],
                            voice=group[0]["voice"],
                            options=options,
                        )
                        for item, pcm in zip(group, pcms):
                            turn_pcms[item["index"]] = pcm
                    else:
                        for item in group:
                            turn_pcms[item["index"]] = engine_inst.synthesize_pcm_advanced(
                                item["text"],
                                voice=item["voice"],
                                ref_audio=item["ref_audio"],
                                options=options,
                            )
                engine_inst.trim_caches()
            synthesis_ms = (time.perf_counter() - start) * 1000

            pause_bytes_list: list[int] = [
                max(0, int(round(options.sample_rate * prepared_turns[idx]["pause_ms"] / 1000.0))) * 2
                if idx < len(turn_pcms) - 1
                else 0
                for idx in range(len(turn_pcms))
            ]
            total_pcm_bytes = sum((len(p) - (len(p) % 2)) for p in turn_pcms) + sum(pause_bytes_list)
            header_len = 44 if fmt == "wav" else 0
            out = bytearray(header_len + total_pcm_bytes)
            if fmt == "wav":
                out[0:44] = _wav_header(total_pcm_bytes, options.sample_rate)
            offset = header_len
            for idx in range(len(turn_pcms)):
                clean = ensure_even_pcm(turn_pcms[idx])
                turn_pcms[idx] = b""
                n = len(clean)
                if n:
                    out[offset : offset + n] = clean
                    offset += n
                offset += pause_bytes_list[idx]
            del turn_pcms

            payload = bytes(out)
            del out

            headers = _build_response_headers(
                request_id=f"conv-{uuid.uuid4().hex[:8]}",
                sample_rate=options.sample_rate,
                speed=1.0,
                synthesis_ms=synthesis_ms,
            )
            headers["X-Turn-Count"] = str(len(prepared_turns))
            media_type = "audio/wav" if fmt == "wav" else "audio/pcm"
            return Response(content=payload, media_type=media_type, headers=headers)
        finally:
            for tmp_path in temp_paths:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            _maybe_reclaim_after_request(heavy=True)


@app.post("/v1/audio/denoise")
async def denoise_endpoint(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> Response:
    require_auth(authorization)
    with _admit_request():
        _fields, audio_path, temp_path = await _parse_audio_upload_or_json(request)
        try:
            def _denoise_sync() -> tuple[bytes, int]:
                with engine_lock:
                    engine_inst = get_engine()
                    return engine_inst.denoise_audio(audio_path or "")

            wav_bytes, sr = await run_in_threadpool(_denoise_sync)
            return Response(
                content=wav_bytes,
                media_type="audio/wav",
                headers={"X-Sample-Rate": str(sr), "Cache-Control": "no-store"},
            )
        finally:
            if temp_path:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
            await run_in_threadpool(lambda: _maybe_reclaim_after_request(heavy=False))


@app.get("/v1/phoneme-dict")
async def get_phoneme_dict(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    require_auth(authorization)
    with registry_lock:
        snapshot = dict(server_phoneme_dict)
    return {"count": len(snapshot), "entries": snapshot}


@app.put("/v1/phoneme-dict")
def update_phoneme_dict(
    request: PhonemeDictUpdateRequest,
    authorization: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    require_auth(authorization)
    cleaned: dict[str, str] = {}
    for k, v in request.entries.items():
        key = str(k).strip()
        val = str(v).strip()
        if not key or not val:
            raise HTTPException(status_code=400, detail="Mục từ điển phát âm không được có khóa hoặc IPA rỗng.")
        cleaned[key] = val

    with registry_lock:
        projected = len(cleaned) if request.replace else len(set(server_phoneme_dict) | set(cleaned))
        if projected > MAX_PHONEME_DICT_ENTRIES:
            raise HTTPException(
                status_code=413,
                detail=f"Từ điển phát âm vượt quá giới hạn ({MAX_PHONEME_DICT_ENTRIES} mục).",
            )
        if request.replace:
            server_phoneme_dict.clear()
        server_phoneme_dict.update(cleaned)
        snapshot = dict(server_phoneme_dict)

    if PHONEME_DICT_PATH:
        try:
            path = Path(PHONEME_DICT_PATH)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass

    return {"count": len(snapshot), "entries": snapshot}


@app.post("/benchmark")
def benchmark(request: BenchmarkRequest, authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    require_auth(authorization)
    validate_format(request.format)
    return run_benchmark(request)


@app.get("/benchmark/last")
async def benchmark_last() -> dict[str, Any]:
    if last_benchmark:
        return last_benchmark
    if BENCHMARK_LATEST_PATH.exists():
        return json.loads(BENCHMARK_LATEST_PATH.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail="Chưa có benchmark")
