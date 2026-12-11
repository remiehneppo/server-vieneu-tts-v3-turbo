# Performance & Resource Optimization Ledger

Reproducible benchmark command (uses `VIENEU_PRELOAD=false`, `VIENEU_FAKE=true`, `VIENEU_MAX_PENDING_REQUESTS=4`):

```bash
python3 scripts/profile_resources.py --repeats 5
```

## Baseline vs. Optimized (`scripts/profile_resources.py`)

| Check | Baseline (`HEAD~0`) | Optimized (median of 5 runs) | Verdict | Notes |
| --- | --- | --- | --- | --- |
| Import `app` | `324.61 ms` (`+39.79 MB` RSS) | `276.34 ms` (`+25.74 MB` RSS) | **kept** | Guarded `_clear_rocm_execstack` + `torch` HIP check to ROCm hosts only, partial 4 KB ELF read instead of full `.so` read (`968.3 MB` max `.so` in GPU image), capped OpenMP/BLAS threads early. |
| `pcm_to_wav` (60s @ 48 kHz = 5.76 MB) | `0.686 ms`, `5.76 MB` peak | `0.639 ms`, `5.76 MB` peak | **kept** | Direct 44-byte `struct.pack` RIFF header without `io.BytesIO` / `wave.open`. |
| `float32_to_pcm16` (60s @ 48 kHz) | `3.027 ms`, `28.80 MB` peak | `3.060 ms`, `11.79 MB` peak | **kept** | `-59%` peak heap allocation via `65536`-sample reusable scratch buffer writing directly into preallocated `bytearray`. |
| `_audio_to_pcm` int16 fast-path (60s @ 48 kHz) | `4.643 ms`, `40.32 MB` peak | `0.576 ms`, `5.76 MB` peak | **kept** | `8.1x` faster and `-85.7%` peak allocation by bypassing float32 upcast when `dtype=int16` and sample rate already matches. |
| `POST /v1/audio/speech/batch` (50 items) | `46.68 ms`, `25.74 MB` peak, RSS `102.76 -> 155.87 MB` | `59.77 ms`, `25.74 MB` peak, RSS `70.20 -> 110.46 MB` | **kept** | Enforces `VIENEU_MAX_BATCH_CHARS`, clamps `batch_size <= VIENEU_MAX_BATCH_SIZE`, frees `pcm_list[idx]` progressively, trims CUDA graphs, and runs `reclaim_memory`. |
| `POST /v1/audio/conversation` (50 turns) | `49.50 ms`, `40.28 MB` peak, RSS `155.87 -> 180.35 MB` | `45.91 ms`, `25.37 MB` peak, RSS `110.46 -> 112.50 MB` | **kept** | `-37%` peak allocation via single preallocated `bytearray` (header + zero-filled pauses) + SHA-256 deduplication of repeated `ref_audio_base64` clips. |
| Oversized `ref_audio_base64` (25 MB -> 413) | `53.346 ms`, `61.167 MB` peak | `0.040 ms`, `0.001 MB` peak | **kept** | `1333x` faster rejection and zero decoded buffer allocation via pre-decode base64 length check. |
| Sustained 200 requests + reclaim | `398.27 ms`, RSS `136.71 MB` | `526.86 ms`, RSS `112.50 -> 110.80 MB` | **kept** | Periodic `gc.collect()` + `torch.cuda.empty_cache()` + `malloc_trim(0)` every `VIENEU_MEMORY_TRIM_INTERVAL=25` requests returns heap pages to Linux (~`0.6 ms/req` amortized). |
| Streaming concurrent abort | `ValueError: generator already executing`, `active_streams=1`, `sem=15` | `exception=null`, `active_streams=0`, `sem=16` | **kept** | Fixed `active_streams`, `stream_semaphore`, and temp file leak on concurrent client abort via `cancel_event` and guarded `cleanup()`. |
| High-concurrency flood (30 reqs, cap=4) | Accepted all 30 unbounded into thread queue | `4` HTTP `200`, `26` fast `429` (`Retry-After: 1`), `/health` max `8.66 ms` | **kept** | Bounded `VIENEU_MAX_PENDING_REQUESTS` admission queue + `async def` read-only endpoints prevent `/health` starvation under load. |

## Additional Resource Guards Implemented
- **Container & script limits:** `MALLOC_ARENA_MAX=2`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, Docker `mem_limit` (`8g` CPU / `16g` GPU & ROCm), Uvicorn `--limit-concurrency 64 --timeout-keep-alive 15`.
- **CUDA graph cap:** `VIENEU_MAX_CUDA_GRAPHS=8` clears accumulated `V3TurboBatchEngine._graphs` entries when sampling parameters vary across requests.
- **Registry caps & multipart cleanup:** `VIENEU_MAX_CUSTOM_VOICES=200`, `VIENEU_MAX_PHONEME_DICT_ENTRIES=10000`, `await form.close()` in multipart parsing, and optional `VIENEU_IDLE_UNLOAD_SECONDS` watchdog.
- **ResourceSampler & GPU probe:** O(1) running accumulators instead of unbounded sample lists; cached GPU CLI availability (`nvidia-smi` / `rocm-smi`) so CPU hosts avoid spawning failing subprocesses every 100 ms.
- **WebUI client (`static/audio.js`, `static/app.js`):** `src.onended` disconnect on `AudioBufferSourceNode`, clearing PCM/mic buffers on `stop()`, ObjectURL reuse instead of embedded `data:audio/wav;base64,...` in batch DOM, and `beforeunload` revocation of all ObjectURLs.
