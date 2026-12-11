# VieNeu TTS Server

Local FastAPI service and built-in **WebUI Studio** for **VieNeu-TTS v3 Turbo** (`pnnbao-ump/VieNeu-TTS-v3-Turbo`) via the `vieneu` SDK. It provides an OpenAI-compatible speech API (`/v1/audio/speech` with sync, chunked streaming, and SSE), real-time `index_stream` PCM synthesis (`/tts`) for `xiaozhi-server`, batch & multi-speaker conversation synthesis, persistent voice enrollment, standalone denoising, and a runtime pronunciation dictionary.

- **Default model:** `pnnbao-ump/VieNeu-TTS-v3-Turbo` (`mode=v3turbo`)
- **Default sample rate:** `48000` Hz mono, signed 16-bit little-endian (native v3 Turbo quality; per-request resampling to `8000`–`48000` Hz supported)
- **Default voice:** `Thục Đoan (Nữ - Miền Nam)`

---

## WebUI Studio

Open `http://127.0.0.1:8004/` after starting the server. The built-in studio requires no Node/build step, supports **Light / Dark** themes, and includes 5 workspaces:

1. **Tổng hợp (Speech Studio):** script editor with quick `[cười]`, `[thở dài]`, `[hắng giọng]` emotion tags, voice search & regional/custom filters, instant voice cloning (file upload or mic recording), `Sync` / `Streaming Audio` / `SSE Events` playback with live waveform + TTFA/RTF telemetry, advanced sampling/phoneme controls, and session history.
2. **Hội thoại (Conversation):** multi-speaker podcast builder with turn reordering and per-turn `pause_ms` using `POST /v1/audio/conversation`.
3. **Hàng loạt (Batch):** multiline batch synthesis via `POST /v1/audio/speech/batch` with per-item playback and download.
4. **Giọng nói & Lọc nhiễu (Voices & Denoise):** persistent voice enrollment (`POST /v1/voices`), custom/preset voice library management (`DELETE /v1/voices/{name}`), and A/B audio denoising (`POST /v1/audio/denoise`).
5. **Từ điển & Hệ thống (Phoneme Dict & System):** runtime pronunciation dictionary (`GET/PUT /v1/phoneme-dict`) with inline IPA editing and pronunciation playback test, model capabilities inspection, and interactive benchmarking.

---

## API Overview

Full request/response schemas, headers, and `curl` examples are documented in [docs/API.md](docs/API.md).

| Method & Path | Purpose |
| --- | --- |
| `GET /` | Serve WebUI Studio |
| `GET /health` | Server health, loaded state, sample rates, active streams, and voice list |
| `GET /v1/models` | Model metadata, supported sample rates, emotion tags, and capabilities |
| `POST /v1/audio/speech` | OpenAI-compatible TTS (`wav`/`pcm`, sync, chunked streaming, or `sse`, plus cloning & sampling) |
| `POST /tts` | Xiaozhi `index_stream` endpoint (`pcm` default; supports `stream=true`, cloning, sampling, `sample_rate`) |
| `POST /v1/audio/speech/batch` | Batch synthesis for 1–100 texts via `infer_batch()` |
| `POST /v1/audio/conversation` | Multi-speaker dialogue stitched with configurable `pause_ms` |
| `GET /v1/voices` | List built-in preset voices (`source: "preset"`) and enrolled custom voices (`source: "custom"`) |
| `POST /v1/voices` | Enroll a 3–8s reference clip (multipart upload or JSON `ref_audio_base64`) |
| `DELETE /v1/voices/{voice_name}` | Delete an enrolled custom voice (preset voices are protected) |
| `POST /v1/audio/denoise` | Denoise an audio clip to 44.1 kHz mono WAV |
| `GET /v1/phoneme-dict` & `PUT /v1/phoneme-dict` | Read or update the server-wide IPA pronunciation dictionary |
| `POST /benchmark` & `GET /benchmark/last` | Run or retrieve latency, RTF, and CPU/RAM/GPU/VRAM benchmark metrics |

### Inline Emotion Cues & Paragraphs

- **Inline emotion tags (experimental):** place `[cười]`, `[thở dài]`, or `[hắng giọng]` directly inside input text (also accepts `[cuoi]`/`[chuckle]`, `[tho dai]`/`[sigh]`, `[hang giong]`/`[clear throat]`, or `<|emotion_1|>`..`<|emotion_3|>`).
- **Paragraph pauses:** line breaks (`\n` / `\n\n`) are preserved so v3 Turbo applies natural boundary pauses.
- **Note on `speed`:** `V3TurboVieNeuTTS.infer()` ignores `speed`. The API accepts `speed` (`0.25–4.0`) for OpenAI/Xiaozhi compatibility and returns header `X-VieNeu-Ignored: speed` when `speed != 1.0` in `v3turbo` mode (`speed` is forwarded when `VIENEU_MODE` is not `v3turbo`, e.g. `v3nano`).

---

## Run With Docker

CPU (ONNX Runtime, torch-free):

```bash
docker compose up --build
```

NVIDIA GPU with NVIDIA Container Toolkit (**CUDA 12.8 + PyTorch 2.8.0**, compatible with RTX 30/40/50 series):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

AMD GPU with ROCm:

```bash
docker compose -f docker-compose.yml -f docker-compose.rocm.yml up --build
```

Both [Dockerfile](Dockerfile) and [docker-compose.yml](docker-compose.yml) configure a `/health` healthcheck and bind-mount `./app.py`, `./voices.json`, `./static`, `./models`, and `./benchmarks`.

For a quick synthetic smoke test without loading real weights:

```bash
VIENEU_FAKE=true PORT=8007 docker compose up --build
```

Verify host Docker NVIDIA GPU access before starting GPU mode:

```bash
./scripts/check_gpu_docker.sh
```

If Docker reports `failed to discover GPU vendor from CDI` or cannot find `nvidia-container-runtime`, install/configure `nvidia-container-toolkit` on the host first.

---

## Local Python

GPU (NVIDIA CUDA 12.8 or AMD ROCm):

```bash
./scripts/install_gpu_local.sh
./scripts/start_gpu_local.sh
```

CPU:

```bash
./scripts/install.sh
./scripts/start.sh
```

---

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `VIENEU_MODEL_ID` | `pnnbao-ump/VieNeu-TTS-v3-Turbo` | Hugging Face model repo ID or local path |
| `VIENEU_MODEL_FILE` | empty | Optional filename override for GGUF/custom checkpoints |
| `VIENEU_MODE` | `v3turbo` | SDK mode (`v3turbo`, `v3nano`, etc.) |
| `VIENEU_MODEL_DIR` | `./models` locally, `/models` in Docker | Model cache directory |
| `HF_HOME` | unset locally, `/models` in Docker | Hugging Face cache root |
| `HUGGINGFACE_HUB_CACHE` | unset locally, `/models/hub` in Docker | Hugging Face Hub cache path |
| `HF_TOKEN` | empty | Optional Hugging Face token to avoid unauthenticated rate limits |
| `VIENEU_DEFAULT_VOICE` | `Thục Đoan (Nữ - Miền Nam)` | Default preset voice |
| `VIENEU_DEVICE` | `cpu` (or `cuda` via GPU compose/scripts) | Execution device (`cpu`, `cuda`) |
| `VIENEU_BACKEND` | `auto` | SDK backend (`auto`, `onnx`, `pytorch`) |
| `VIENEU_PRECISION` | `fp32` | CPU/ONNX quantization (`fp32` or `int8` for AVX-VNNI CPUs) |
| `VIENEU_SAMPLE_RATE` | `48000` | Default API output sample rate (`8000`–`48000`; set `24000` for legacy 24 kHz clients) |
| `VIENEU_MAX_BATCH_SIZE` | `32` | Maximum chunk batch size on GPU |
| `VIENEU_MAX_STREAMS` | `16` | Maximum concurrent GPU `infer_stream()` slots |
| `VIENEU_MAX_PENDING_REQUESTS` | `16` | Maximum queued synthesis/enrollment requests before fast `429` shedding |
| `VIENEU_BABBLE_RETRIES` | `2` | Retries to prevent trailing babble on short chunks |
| `VIENEU_APPLY_WATERMARK` | `true` | Default audio watermark setting |
| `VIENEU_MAX_CHARS` | `20000` | Maximum input text length per request |
| `VIENEU_MAX_BATCH_CHARS` | `100000` | Maximum combined characters across `/v1/audio/speech/batch` or `/v1/audio/conversation` |
| `VIENEU_MAX_CUSTOM_VOICES` | `200` | Maximum number of enrolled custom voices kept in memory |
| `VIENEU_MAX_PHONEME_DICT_ENTRIES` | `10000` | Maximum entries in server-wide pronunciation dictionary |
| `VIENEU_MEMORY_TRIM_INTERVAL` | `25` | Run `gc.collect()`, CUDA cache empty, and `malloc_trim(0)` every N requests (`0` disables periodic trim) |
| `VIENEU_MAX_CUDA_GRAPHS` | `8` | Maximum cached CUDA graphs in `V3TurboBatchEngine` before resetting |
| `VIENEU_IDLE_UNLOAD_SECONDS` | `0` | Optional idle timeout (seconds) to unload model weights from RAM/VRAM (`0` keeps model loaded) |
| `VIENEU_CLEAR_EXECSTACK` | `false` | Force ELF `PT_GNU_STACK` scan at startup (auto-enabled only on ROCm hosts) |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` (CUDA) | PyTorch CUDA caching allocator configuration |
| `MALLOC_ARENA_MAX` | `2` (Docker/scripts) | Limits glibc malloc arenas to curb RSS fragmentation under multi-threaded load |
| `UVICORN_LIMIT_CONCURRENCY` | `64` (Docker/scripts) | Maximum concurrent HTTP connections accepted by Uvicorn |
| `UVICORN_KEEPALIVE` | `15` (Docker/scripts) | Uvicorn HTTP keep-alive timeout in seconds |
| `UVICORN_BACKLOG` | `128` (Docker/scripts) | Maximum Uvicorn socket listen backlog |
| `VIENEU_MEM_LIMIT` | `8g` (CPU) / `16g` (GPU/ROCm) | Docker Compose container memory limit |
| `VIENEU_CUSTOM_VOICES_PATH` | `./models/custom_voices.json` (`/models/custom_voices.json` in Docker) | Persistence path for enrolled custom voices (`.meta.json` sidecar) |
| `VIENEU_PHONEME_DICT_PATH` | empty | Optional JSON file path to load/save server-wide IPA overrides |
| `VIENEU_MAX_UPLOAD_MB` | `20` | Maximum size in MB for uploaded/base64 reference audio |
| `VIENEU_CORS_ORIGINS` | `*` | Comma-separated CORS allowed origins |
| `VIENEU_ALLOWED_REF_DIR` | empty | Optional directory allowlist for server-side `ref_audio` file paths |
| `VIENEU_PRELOAD` | `true` | Load model during FastAPI startup lifespan |
| `VIENEU_FAKE` | `false` | Synthetic sine-wave test engine (no model weights loaded) |
| `TTS_API_KEY` | empty | Optional Bearer token required for synthesis and mutation endpoints |
| `PORT` | `8004` | Server listen port |

---

## Xiaozhi Integration

The server defaults to **48000 Hz**. If your `xiaozhi-server` setup expects **24000 Hz** PCM/WAV, either start the server with `VIENEU_SAMPLE_RATE=24000` or pass `"sample_rate": 24000` in the request payload.

OpenAI-compatible provider:

```yaml
type: openai
api_url: http://vieneu-tts-server:8004/v1/audio/speech
model: vieneu-v3-turbo
voice: Thục Đoan (Nữ - Miền Nam)
format: wav
```

Realtime provider:

```yaml
type: index_stream
api_url: http://vieneu-tts-server:8004/tts
voice: Thục Đoan (Nữ - Miền Nam)
audio_format: pcm
```

See [examples/xiaozhi-config.yaml](examples/xiaozhi-config.yaml) for a fuller snippet.

---

## CLI Smoke Test, Benchmark & Tests

With the service running:

```bash
# Basic WAV check
./scripts/test_tts.py

# Streaming 48 kHz + sampling options
./scripts/test_tts.py --base-url http://127.0.0.1:8004 \
  --text "Xin chào [cười]!" --sample-rate 48000 --temperature 0.85 --stream

# SSE streaming check
./scripts/test_tts.py --stream --stream-format sse --output /tmp/sse-events.txt

# Clone from local clip
./scripts/test_tts.py --ref-audio /path/to/sample.wav --output /tmp/cloned.wav
```

Run throughput & resource benchmark (writes JSON to `benchmarks/latest.json`):

```bash
./scripts/benchmark.py --cold-start
```

Run the automated test suite:

```bash
pytest -v
```
