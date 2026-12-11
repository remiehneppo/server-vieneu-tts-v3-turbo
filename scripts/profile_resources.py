#!/usr/bin/env python3
"""Reproducible resource & memory profiler for VieNeu TTS Server.

Runs 9 deterministic micro- and integration benchmarks under
``VIENEU_PRELOAD=false`` and ``VIENEU_FAKE=true`` to measure:
  1. pcm_to_wav peak allocation & latency (60s @ 48 kHz)
  2. float32_to_pcm16 peak allocation & latency (60s @ 48 kHz)
  3. VieNeuEngine._audio_to_pcm int16 fast-path peak allocation & latency
  4. POST /v1/audio/speech/batch (50 items) peak allocation & RSS delta
  5. POST /v1/audio/conversation (50 turns) peak allocation & RSS delta
  6. Oversized ref_audio_base64 (25 MB -> 413) peak allocation & latency
  7. Sustained 200 requests RSS growth & post-reclaim RSS
  8. Streaming concurrent abort safety (no exception, no semaphore/stream/tmp leak)
  9. High-concurrency flood admission control + /health latency
"""
from __future__ import annotations

import argparse
import base64
import gc
import importlib
import json
import os
import statistics
import sys
import tempfile
import threading
import time
import tracemalloc
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _rss_mb(proc: psutil.Process) -> float:
    return float(proc.memory_info().rss / (1024 * 1024))


def _measure_fn(fn: Callable[[], Any], repeats: int = 3) -> tuple[float, float]:
    """Return (median_ms, median_peak_mb) across ``repeats`` fresh runs."""
    latencies: list[float] = []
    peaks: list[float] = []
    for _ in range(repeats):
        gc.collect()
        tracemalloc.start()
        t0 = time.perf_counter()
        res = fn()
        latencies.append((time.perf_counter() - t0) * 1000.0)
        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak / 1e6)
        del res
    return float(statistics.median(latencies)), float(statistics.median(peaks))


def run_profile(repeats: int = 3) -> dict[str, Any]:
    os.environ["VIENEU_PRELOAD"] = "false"
    os.environ["VIENEU_FAKE"] = "true"
    os.environ.setdefault("VIENEU_MAX_PENDING_REQUESTS", "4")

    proc = psutil.Process(os.getpid())
    rss_before_import = _rss_mb(proc)
    t_imp0 = time.perf_counter()
    import app
    import_ms = (time.perf_counter() - t_imp0) * 1000.0
    rss_after_import = _rss_mb(proc)

    from fastapi.testclient import TestClient

    app.engine = app.FakeEngine(sample_rate=48000)
    client = TestClient(app.app)

    results: dict[str, Any] = {
        "import": {
            "ms": round(import_ms, 2),
            "rss_before_mb": round(rss_before_import, 2),
            "rss_after_mb": round(rss_after_import, 2),
            "rss_delta_mb": round(rss_after_import - rss_before_import, 2),
        }
    }

    # 1. pcm_to_wav (60s @ 48 kHz = 5.76 MB PCM)
    pcm_60s = b"\x01\x02" * (48000 * 60)
    ms, peak_mb = _measure_fn(lambda: app.pcm_to_wav(pcm_60s, 48000), repeats=repeats)
    results["pcm_to_wav_60s"] = {
        "input_mb": round(len(pcm_60s) / 1e6, 2),
        "median_ms": round(ms, 3),
        "peak_mb": round(peak_mb, 2),
        "peak_ratio": round(peak_mb / (len(pcm_60s) / 1e6), 2),
    }
    del pcm_60s

    # 2. float32_to_pcm16 (60s @ 48 kHz = 11.52 MB float32 -> 5.76 MB PCM)
    arr_60s = np.linspace(-0.8, 0.8, 48000 * 60, dtype=np.float32)
    ms, peak_mb = _measure_fn(lambda: app.float32_to_pcm16(arr_60s), repeats=repeats)
    results["float32_to_pcm16_60s"] = {
        "median_ms": round(ms, 3),
        "peak_mb": round(peak_mb, 2),
    }
    del arr_60s

    # 3. _audio_to_pcm int16 fast-path (60s @ 48 kHz)
    class _StubSdk:
        sample_rate = 48000

    orig_vieneu = sys.modules.get("vieneu")
    sys.modules["vieneu"] = types.SimpleNamespace(Vieneu=lambda **_kw: _StubSdk())
    try:
        real_like_engine = app.VieNeuEngine()
    finally:
        if orig_vieneu is None:
            sys.modules.pop("vieneu", None)
        else:
            sys.modules["vieneu"] = orig_vieneu

    int16_60s = np.full(48000 * 60, 1234, dtype=np.int16)
    ms, peak_mb = _measure_fn(lambda: real_like_engine._audio_to_pcm(int16_60s, 48000), repeats=repeats)
    results["audio_to_pcm_int16_60s"] = {
        "median_ms": round(ms, 3),
        "peak_mb": round(peak_mb, 2),
    }
    del int16_60s, real_like_engine

    def _measure_post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        rss_before = _rss_mb(proc)

        def _call() -> None:
            resp = client.post(url, json=payload)
            assert resp.status_code == 200
            meta["resp_mb"] = len(resp.content) / 1e6

        median_ms, peak_mb = _measure_fn(_call, repeats=repeats)
        rss_after = _rss_mb(proc)
        return {
            "resp_mb": round(meta.get("resp_mb", 0.0), 2),
            "median_ms": round(median_ms, 2),
            "peak_mb": round(peak_mb, 2),
            "rss_before_mb": round(rss_before, 2),
            "rss_after_mb": round(rss_after, 2),
        }

    # 4. Batch 50 items
    inputs_50 = [f"Xin chào đây là câu thử nghiệm số {i} để đo bộ nhớ batch." for i in range(50)]
    results["batch_50_items"] = _measure_post(
        "/v1/audio/speech/batch",
        {"inputs": inputs_50, "response_format": "wav"},
    )

    # 5. Conversation 50 turns
    turns_50 = [
        {"voice": "Thục Đoan" if i % 2 == 0 else "Minh Đức", "text": f"Lượt hội thoại số {i} kiểm tra ghép âm thanh."}
        for i in range(50)
    ]
    results["conversation_50_turns"] = _measure_post(
        "/v1/audio/conversation",
        {"turns": turns_50, "response_format": "wav"},
    )

    # 6. Oversized ref_audio_base64 (25 MB -> 413)
    big_b64 = base64.b64encode(b"\x00" * (25 * 1024 * 1024)).decode("ascii")

    def _reject_b64() -> int:
        try:
            app._extract_reference_audio(ref_audio_base64=big_b64)
            return 200
        except Exception as exc:
            return int(getattr(exc, "status_code", 500))

    ms, peak_mb = _measure_fn(_reject_b64, repeats=repeats)
    results["oversized_b64_25mb"] = {
        "status": _reject_b64(),
        "median_ms": round(ms, 3),
        "peak_mb": round(peak_mb, 3),
    }
    del big_b64

    # 7. Sustained 200 sequential requests + reclaim
    gc.collect()
    rss_s0 = _rss_mb(proc)
    rss_peak = rss_s0
    t0 = time.perf_counter()
    for i in range(200):
        r = client.post("/v1/audio/speech", json={"input": f"Kiểm tra tải dài hạn lần {i}.", "response_format": "wav"})
        assert r.status_code == 200
        if i % 25 == 0:
            rss_peak = max(rss_peak, _rss_mb(proc))
    sustained_ms = (time.perf_counter() - t0) * 1000.0
    rss_s1 = _rss_mb(proc)
    reclaim_fn = getattr(app, "reclaim_memory", None)
    if callable(reclaim_fn):
        reclaim_fn(force_gc=True, clear_cuda=True)
    else:
        gc.collect()
    rss_reclaimed = _rss_mb(proc)
    results["sustained_200_requests"] = {
        "total_ms": round(sustained_ms, 2),
        "rss_start_mb": round(rss_s0, 2),
        "rss_peak_mb": round(max(rss_peak, rss_s1), 2),
        "rss_end_mb": round(rss_s1, 2),
        "rss_after_reclaim_mb": round(rss_reclaimed, 2),
    }

    # 8. Streaming concurrent abort safety
    class _SlowStreamEngine(app.FakeEngine):
        def synthesize_stream(self, text, voice=None, ref_audio=None, options=None):
            for _ in range(5):
                time.sleep(0.05)
                yield b"\x00\x00" * 4800

    app.engine = _SlowStreamEngine(sample_rate=48000)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tf.write(app.pcm_to_wav(b"\x00\x00" * 480, 48000))
        tmp_ref_path = tf.name

    sem_before = app.stream_semaphore._value
    with app.active_streams_lock:
        streams_before = app.active_streams
    gen, cleanup = app._stream_chunks_with_guard(
        "kiểm tra abort streaming", None, tmp_ref_path, None, app.InferenceOptions()
    )
    # Force temp cleanup path test too
    ref_b64 = base64.b64encode(app.pcm_to_wav(b"\x00\x00" * 480, 48000)).decode("ascii")
    try:
        os.unlink(tmp_ref_path)
    except OSError:
        pass
    cleanup()
    gen.close()

    gen2, cleanup2 = app._stream_chunks_with_guard(
        "kiểm tra abort concurrent", None, None, ref_b64, app.InferenceOptions()
    )
    _first = next(gen2)

    def _pull_next() -> None:
        try:
            next(gen2)
        except Exception:
            pass

    th = threading.Thread(target=_pull_next)
    th.start()
    time.sleep(0.01)
    abort_exc = None
    try:
        cleanup2()
    except Exception as exc:
        abort_exc = f"{type(exc).__name__}: {exc}"
    th.join(timeout=2.0)
    sem_after = app.stream_semaphore._value
    with app.active_streams_lock:
        streams_after = app.active_streams
    results["streaming_concurrent_abort"] = {
        "exception": abort_exc,
        "active_streams_before": streams_before,
        "active_streams_after": streams_after,
        "semaphore_before": sem_before,
        "semaphore_after": sem_after,
    }

    # 9. High-concurrency flood (30 concurrent requests against slow engine)
    class _SlowEngine(app.FakeEngine):
        def synthesize_pcm(self, text, voice=None, speed=1.0, ref_audio=None):
            time.sleep(0.15)
            return super().synthesize_pcm(text, voice=voice, speed=speed, ref_audio=ref_audio)

    app.engine = _SlowEngine(sample_rate=48000)
    statuses: list[int] = []
    health_ms: list[float] = []

    def _flood_one(_: int) -> None:
        r = client.post("/tts", json={"text": "Xin chào"})
        statuses.append(r.status_code)

    def _probe_health() -> None:
        time.sleep(0.03)
        for _ in range(3):
            t_h0 = time.perf_counter()
            r = client.get("/health")
            if r.status_code == 200:
                health_ms.append((time.perf_counter() - t_h0) * 1000.0)
            time.sleep(0.03)

    with ThreadPoolExecutor(max_workers=32) as ex:
        futs = [ex.submit(_flood_one, i) for i in range(30)]
        hf = ex.submit(_probe_health)
        hf.result()
        for fut in futs:
            fut.result()

    results["flood_admission_30"] = {
        "status_counts": {str(code): statuses.count(code) for code in sorted(set(statuses))},
        "health_max_ms": round(max(health_ms or [0.0]), 2),
        "health_median_ms": round(statistics.median(health_ms or [0.0]), 2),
    }

    # Ensure clean module reload compatibility
    importlib.invalidate_caches()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile VieNeu TTS server memory and resource usage.")
    parser.add_argument("--repeats", type=int, default=3, help="Number of repetitions for median metrics.")
    parser.add_argument("--output", default="", help="Optional path to write JSON report.")
    args = parser.parse_args()

    report = run_profile(repeats=max(1, args.repeats))
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    print(payload)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
