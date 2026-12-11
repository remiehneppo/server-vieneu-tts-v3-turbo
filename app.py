import base64
import inspect
import io
import json
import math
import os
import re
import secrets
import struct
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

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
DEVICE = os.getenv("VIENEU_DEVICE", "cpu")
MODE = os.getenv("VIENEU_MODE", "v3turbo")
BACKEND = os.getenv("VIENEU_BACKEND", "auto")
PRECISION = os.getenv("VIENEU_PRECISION", "fp32")
N_GPU_LAYERS = int(os.getenv("VIENEU_N_GPU_LAYERS", "0"))
THREADS = int(os.getenv("VIENEU_THREADS", str(max((os.cpu_count() or 2) - 1, 1))))
N_CTX = int(os.getenv("VIENEU_N_CTX", "2048"))
MAX_BATCH_SIZE = int(os.getenv("VIENEU_MAX_BATCH_SIZE", "32"))
MAX_STREAMS = int(os.getenv("VIENEU_MAX_STREAMS", "16"))
BABBLE_RETRIES = int(os.getenv("VIENEU_BABBLE_RETRIES", "2"))
APPLY_WATERMARK = os.getenv("VIENEU_APPLY_WATERMARK", "true").lower() == "true"

SAMPLE_RATE = int(os.getenv("VIENEU_SAMPLE_RATE", "48000"))
SUPPORTED_SAMPLE_RATES = (8000, 16000, 22050, 24000, 44100, 48000)
DEFAULT_VOICE = os.getenv("VIENEU_DEFAULT_VOICE", "Thục Đoan (Nữ - Miền Nam)")
API_KEY = os.getenv("TTS_API_KEY", "")
PRELOAD = os.getenv("VIENEU_PRELOAD", "true").lower() == "true"
USE_FAKE_ENGINE = os.getenv("VIENEU_FAKE", "false").lower() == "true"
MAX_CHARS_DEFAULT = int(os.getenv("VIENEU_MAX_CHARS", "20000"))
MAX_UPLOAD_BYTES = int(os.getenv("VIENEU_MAX_UPLOAD_MB", "20")) * 1024 * 1024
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


def _clear_rocm_execstack() -> None:
    try:
        import sys
        for base in sys.path:
            site = Path(base)
            if not site.is_dir() or "site-packages" not in str(site):
                continue
            for p in site.rglob("*.so*"):
                if p.is_symlink() or not p.is_file():
                    continue
                data = p.read_bytes()[:4096]
                if data[:4] != b"\x7fELF":
                    continue
                e_phoff = struct.unpack("<Q", data[32:40])[0]
                e_phentsize, e_phnum = struct.unpack("<HH", data[54:58])
                for i in range(e_phnum):
                    off = e_phoff + i * e_phentsize
                    p_type, p_flags = struct.unpack("<II", data[off : off + 8])
                    if p_type == 0x6474E551 and (p_flags & 1):
                        with open(p, "r+b") as f:
                            f.seek(off + 4)
                            f.write(struct.pack("<I", p_flags & ~1))
    except Exception:
        pass


_clear_rocm_execstack()

# On AMD ROCm, disable fused CUDA graph by default to prevent hipGraph multinomial issues
if "VIENEU_FUSED_FRAME" not in os.environ:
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


engine: Optional["TTSEngine"] = None
last_benchmark: Optional[dict[str, Any]] = None
engine_lock = threading.Lock()
registry_lock = threading.Lock()
stream_semaphore = threading.BoundedSemaphore(max(1, MAX_STREAMS))
active_streams_lock = threading.Lock()
active_streams = 0
custom_voices: dict[str, dict[str, Any]] = _load_initial_custom_voices()
server_phoneme_dict: dict[str, str] = _load_initial_phoneme_dict()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if PRELOAD:
        get_engine()
    yield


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
    texts: Optional[list[str]] = None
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
    arr = np.clip(arr, -1.0, 1.0)
    return (arr * 32767.0).astype("<i2").tobytes()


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


def pcm_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return wav_buf.getvalue()


def streaming_wav_header(sample_rate: int) -> bytes:
    """44-byte WAV header with 0xFFFFFFFF sizes so players start immediately on stream."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.setnframes(0)
    raw = bytearray(buf.getvalue())
    struct.pack_into("<I", raw, 4, 0xFFFFFFFF)
    struct.pack_into("<I", raw, len(raw) - 4, 0xFFFFFFFF)
    return bytes(raw)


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
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return cleaned
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return cleaned
        return {k: v for k, v in cleaned.items() if k in params}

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
            close_fn = getattr(stream_gen, "close", None)
            if callable(close_fn):
                close_fn()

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
            if raw_arr.dtype.kind == "i":
                scale = 2147483648.0 if raw_arr.dtype.itemsize >= 4 else 32768.0
                arr = raw_arr.astype(np.float32) / scale
            elif raw_arr.dtype.kind == "u":
                arr = (raw_arr.astype(np.float32) - 128.0) / 128.0
            else:
                arr = raw_arr.astype(np.float32)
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

class ResourceSampler:
    def __init__(self) -> None:
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.cpu_values: list[float] = []
        self.ram_values: list[float] = []
        self.gpu_utils: list[float] = []
        self.vram_values: list[float] = []
        self.gpu_name: Optional[str] = None
        self.process = None
        try:
            import psutil

            self.process = psutil.Process(os.getpid())
            self.process.cpu_percent(interval=None)
        except Exception:
            self.process = None

    def start(self) -> None:
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self) -> dict[str, Any]:
        self.running = False
        if self.thread:
            self.thread.join(timeout=1)
        return {
            "cpu_percent_avg": average(self.cpu_values),
            "cpu_percent_max": max(self.cpu_values or [0.0]),
            "ram_mb_start": self.ram_values[0] if self.ram_values else 0.0,
            "ram_mb_peak": max(self.ram_values or [0.0]),
            "ram_mb_end": self.ram_values[-1] if self.ram_values else 0.0,
            "gpu_name": self.gpu_name,
            "gpu_util_avg": average(self.gpu_utils) if self.gpu_utils else None,
            "gpu_util_max": max(self.gpu_utils) if self.gpu_utils else None,
            "vram_mb_start": self.vram_values[0] if self.vram_values else None,
            "vram_mb_peak": max(self.vram_values) if self.vram_values else None,
            "vram_mb_end": self.vram_values[-1] if self.vram_values else None,
        }

    def _loop(self) -> None:
        while self.running:
            self._sample()
            time.sleep(0.1)
        self._sample()

    def _sample(self) -> None:
        if self.process:
            try:
                self.cpu_values.append(float(self.process.cpu_percent(interval=None)))
                self.ram_values.append(float(self.process.memory_info().rss / 1024 / 1024))
            except Exception:
                pass
        gpu = sample_gpu_metrics()
        if gpu:
            self.gpu_name = gpu["name"]
            self.gpu_utils.append(gpu["util"])
            self.vram_values.append(gpu["vram"])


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


def is_builtin_voice(name: str) -> bool:
    needle = normalize_voice_key(name)
    for voice in VOICES:
        candidates = [voice["id"], voice["name"], voice["label"], *voice.get("aliases", [])]
        if any(normalize_voice_key(candidate) == needle for candidate in candidates):
            return True
    return False


def all_voices() -> list[dict[str, Any]]:
    with registry_lock:
        return [*VOICES, *custom_voices.values()]


def resolve_voice(value: Optional[str]) -> dict[str, Any]:
    requested = value or DEFAULT_VOICE
    needle = normalize_voice_key(requested)
    pool = all_voices()
    for voice in pool:
        candidates = [
            voice.get("id", ""),
            voice.get("name", ""),
            voice.get("label", ""),
            *voice.get("aliases", []),
        ]
        if any(candidate and normalize_voice_key(candidate) == needle for candidate in candidates):
            return voice
    for voice in pool:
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


def _extract_reference_audio(
    ref_audio: Optional[str] = None,
    ref_audio_base64: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Resolve reference audio from either a file path or base64 string.

    Returns (effective_path, temp_file_to_cleanup).
    """
    if ref_audio_base64:
        clean_b64 = (
            ref_audio_base64.split(",", 1)[-1]
            if ref_audio_base64.startswith("data:")
            else ref_audio_base64
        )
        try:
            audio_data = base64.b64decode(clean_b64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"ref_audio_base64 không hợp lệ: {exc}") from exc
        if len(audio_data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio mẫu vượt quá giới hạn dung lượng.")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_data)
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
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Thiếu trường file trong multipart form.")
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio mẫu vượt quá giới hạn dung lượng.")
        ext = _CLIP_EXTS.get(os.path.splitext(getattr(upload, "filename", "") or "")[1].lower(), ".wav")
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(data)
            temp_path = tmp.name
        fields = {k: v for k, v in form.items() if k != "file"}
        return fields, temp_path, temp_path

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

def synthesize(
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

    if output_format == "wav":
        return pcm_to_wav(pcm, opts.sample_rate), "audio/wav", synthesis_ms, voice_info
    return pcm, "audio/pcm", synthesis_ms, voice_info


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


def _stream_chunks_with_guard(
    text: str,
    voice_name: Optional[str],
    ref_audio: Optional[str],
    ref_audio_base64: Optional[str],
    options: InferenceOptions,
) -> tuple[Iterator[bytes], Callable[[], None]]:
    global active_streams
    clean_text = validate_text(text)
    effective_ref_audio, temp_ref_path = _extract_reference_audio(ref_audio, ref_audio_base64)
    if effective_ref_audio:
        voice_info = {"id": "custom_clone", "name": "Custom Clone", "label": "Custom Voice Clone"}
    else:
        voice_info = resolve_voice(voice_name)

    with engine_lock:
        engine_inst = get_engine()
    concurrent = engine_inst.supports_concurrent_streaming()

    if concurrent:
        acquired = stream_semaphore.acquire(blocking=False)
        if not acquired:
            if temp_ref_path:
                try:
                    os.unlink(temp_ref_path)
                except OSError:
                    pass
            raise HTTPException(
                status_code=429,
                detail=f"Đạt giới hạn luồng streaming đồng thời ({MAX_STREAMS}). Vui lòng thử lại sau.",
            )

    cleanup_lock = threading.Lock()
    state = {"cleaned": False, "counted": False, "inner_gen": None}

    def cleanup() -> None:
        with cleanup_lock:
            if state["cleaned"]:
                return
            state["cleaned"] = True
        inner_gen = state["inner_gen"]
        if inner_gen is not None:
            close_fn = getattr(inner_gen, "close", None)
            if callable(close_fn):
                close_fn()
        if state["counted"]:
            with active_streams_lock:
                global active_streams
                active_streams = max(0, active_streams - 1)
        if concurrent:
            stream_semaphore.release()
        if temp_ref_path:
            try:
                os.unlink(temp_ref_path)
            except OSError:
                pass

    def _iterator() -> Iterator[bytes]:
        global active_streams
        with active_streams_lock:
            active_streams += 1
        state["counted"] = True
        try:
            if concurrent:
                inner_gen = engine_inst.synthesize_stream(
                    clean_text,
                    voice=voice_info,
                    ref_audio=effective_ref_audio,
                    options=options,
                )
                state["inner_gen"] = inner_gen
                for chunk in inner_gen:
                    yield chunk
            else:
                with engine_lock:
                    inner_gen = engine_inst.synthesize_stream(
                        clean_text,
                        voice=voice_info,
                        ref_audio=effective_ref_audio,
                        options=options,
                    )
                    state["inner_gen"] = inner_gen
                    for chunk in inner_gen:
                        yield chunk
        finally:
            cleanup()

    return _iterator(), cleanup


# ---------------------------------------------------------------------------
# Metrics & Benchmark
# ---------------------------------------------------------------------------

def audio_duration_sec(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> float:
    return len(pcm) / (sample_rate * 2)


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def sample_gpu_metrics() -> Optional[dict[str, Any]]:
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
    global engine, last_benchmark
    target_rate = validate_sample_rate(request.sample_rate)
    cold_start_ms = None
    if request.cold_start:
        with engine_lock:
            engine = None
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
        pcm, _media_type, synthesis_ms, voice = synthesize(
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
def webui_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="WebUI chưa được cài đặt.")
    return FileResponse(index_path, media_type="text/html; charset=utf-8")


@app.get("/health")
def health() -> dict[str, Any]:
    with active_streams_lock:
        current_streams = active_streams
    native_rate = engine.native_sample_rate if engine is not None else (48000 if MODE == "v3turbo" else SAMPLE_RATE)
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
        "apply_watermark": APPLY_WATERMARK,
        "sample_rate": SAMPLE_RATE,
        "native_sample_rate": native_rate,
        "default_voice": DEFAULT_VOICE,
        "loaded": engine is not None,
        "custom_voices_count": custom_count,
        "active_streams": current_streams,
        "voices": [voice["name"] for voice in all_voices()],
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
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
                "native_sample_rate": engine.native_sample_rate if engine is not None else 48000,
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
def voices() -> dict[str, Any]:
    return {"object": "list", "data": all_voices()}


@app.post("/v1/voices", status_code=201)
async def create_voice(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    require_auth(authorization)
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
        with registry_lock:
            custom_voices[name] = voice_record
            if persist:
                _save_custom_voices_meta(custom_voices)
        return voice_record
    finally:
        if temp_path:
            try:
                os.unlink(temp_path)
            except OSError:
                pass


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
    options = InferenceOptions.from_request(
        request,
        speed=request.speed,
        batch_size=request.batch_size,
    )
    effective_ref_audio, temp_ref_path = _extract_reference_audio(
        request.ref_audio,
        request.ref_audio_base64,
    )
    if effective_ref_audio:
        voice_info = {"id": "custom_clone", "name": "Custom Clone", "label": "Custom Voice Clone"}
    else:
        voice_info = resolve_voice(request.voice)

    try:
        start = time.perf_counter()
        with engine_lock:
            engine_inst = get_engine()
            pcm_list = engine_inst.synthesize_batch(
                cleaned_texts,
                voice=voice_info,
                ref_audio=effective_ref_audio,
                options=options,
            )
        synthesis_ms = (time.perf_counter() - start) * 1000
    finally:
        if temp_ref_path:
            try:
                os.unlink(temp_ref_path)
            except OSError:
                pass

    items: list[dict[str, Any]] = []
    total_duration = 0.0
    for idx, (txt, pcm) in enumerate(zip(cleaned_texts, pcm_list)):
        duration = audio_duration_sec(pcm, options.sample_rate)
        total_duration += duration
        payload_bytes = pcm_to_wav(pcm, options.sample_rate) if fmt == "wav" else pcm
        items.append(
            {
                "index": idx,
                "text": txt,
                "audio_base64": base64.b64encode(payload_bytes).decode("ascii"),
                "audio_bytes": len(payload_bytes),
                "audio_duration_sec": duration,
            }
        )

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


@app.post("/v1/audio/conversation")
def conversation_speech(
    request: ConversationRequest,
    authorization: Optional[str] = Header(default=None),
) -> Response:
    require_auth(authorization)
    fmt = validate_format(request.response_format)
    options = InferenceOptions.from_request(request, batch_size=request.batch_size)

    prepared_turns: list[dict[str, Any]] = []
    temp_paths: list[str] = []
    try:
        for idx, turn in enumerate(request.turns):
            cleaned_text = validate_text(turn.text)
            eff_ref, tmp_ref = _extract_reference_audio(turn.ref_audio, turn.ref_audio_base64)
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
        synthesis_ms = (time.perf_counter() - start) * 1000
    finally:
        for tmp_path in temp_paths:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    stitched = bytearray()
    for idx, pcm in enumerate(turn_pcms):
        stitched.extend(ensure_even_pcm(pcm))
        if idx < len(turn_pcms) - 1:
            stitched.extend(silence_pcm(prepared_turns[idx]["pause_ms"], options.sample_rate))

    final_pcm = bytes(stitched)
    headers = _build_response_headers(
        request_id=f"conv-{uuid.uuid4().hex[:8]}",
        sample_rate=options.sample_rate,
        speed=1.0,
        synthesis_ms=synthesis_ms,
    )
    headers["X-Turn-Count"] = str(len(prepared_turns))
    if fmt == "wav":
        return Response(content=pcm_to_wav(final_pcm, options.sample_rate), media_type="audio/wav", headers=headers)
    return Response(content=final_pcm, media_type="audio/pcm", headers=headers)


@app.post("/v1/audio/denoise")
async def denoise_endpoint(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> Response:
    require_auth(authorization)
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


@app.get("/v1/phoneme-dict")
def get_phoneme_dict(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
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
def benchmark_last() -> dict[str, Any]:
    if last_benchmark:
        return last_benchmark
    if BENCHMARK_LATEST_PATH.exists():
        return json.loads(BENCHMARK_LATEST_PATH.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail="Chưa có benchmark")
