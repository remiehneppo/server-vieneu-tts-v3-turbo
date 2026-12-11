# VieNeu TTS Server — API Reference

Base URL (default): `http://127.0.0.1:8004`

## Authentication & Common Headers

- If `TTS_API_KEY` is configured, protected endpoints require:
  `Authorization: Bearer <TTS_API_KEY>` (returns `401` when missing or invalid).
- Synthesis, batch, conversation, voice enrollment, denoise, and benchmark endpoints enforce an admission queue (`VIENEU_MAX_PENDING_REQUESTS`, default `16`); overload returns `429 Too Many Requests` with `Retry-After: 1`.
- Synthesis responses include diagnostic headers:
  - `X-Request-Id`: unique request identifier (`spk-...`, `tts-...`, `conv-...`)
  - `X-Sample-Rate`: output sample rate in Hz
  - `X-Synthesis-Ms`: server-side synthesis duration (non-streaming responses)
  - `X-VieNeu-Ignored`: comma-separated fields ignored by the active model mode (e.g. `speed` when `speed != 1.0` in `v3turbo` mode)
  - `X-Turn-Count`: number of turns stitched in `/v1/audio/conversation`

## Supported Values

- **Sample rates (`sample_rate`):** `8000`, `16000`, `22050`, `24000`, `44100`, `48000` (default `48000` via `VIENEU_SAMPLE_RATE`)
- **Audio formats:** `wav` (mono 16-bit PCM with RIFF header) or `pcm` (raw signed 16-bit little-endian mono PCM)
- **Inline emotion cues (experimental):** `[cười]`, `[thở dài]`, `[hắng giọng]` (also `[cuoi]`/`[chuckle]`, `[tho dai]`/`[sigh]`, `[hang giong]`/`[clear throat]`, `<|emotion_1|>`..`<|emotion_3|>`)

---

## Discovery & Health

### `GET /health`
Returns server configuration, loaded status, active streams, pending queue counts (`pending_requests`, `max_pending_requests`), memory/GC telemetry (`memory_rss_mb`, `total_requests`, `memory_trims`), and available voice names.

### `GET /v1/models`
OpenAI-style model discovery listing supported `sample_rates`, `response_formats`, `stream_formats`, `emotion_tags`, and `capabilities`.

---

## Speech Synthesis

### `POST /v1/audio/speech`
OpenAI-compatible endpoint supporting synchronous WAV/PCM, chunked HTTP audio streaming, and SSE streaming.

**Request JSON fields:**
- `model` (string, default `"vieneu-v3-turbo"`)
- `input` (string, required; preserves `\n` for paragraph pauses)
- `voice` (string, optional; preset or enrolled custom voice name/ID/alias)
- `ref_audio` (string, optional; server-side clip path — restricted by `VIENEU_ALLOWED_REF_DIR` if set)
- `ref_audio_base64` (string, optional; raw base64 or `data:audio/...;base64,...` clip, max `VIENEU_MAX_UPLOAD_MB` MB)
- `response_format` (`"wav"` | `"pcm"`, default `"wav"`)
- `stream` (bool, default `false`)
- `stream_format` (`"audio"` | `"sse"`, default `"audio"`)
- `sample_rate` (int, optional)
- `speed` (float `0.25–4.0`, default `1.0` — ignored on `v3turbo`, forwarded on `v3nano`)
- **Advanced sampling & cloning options:**
  - `temperature` (`0.0–2.0`), `top_k` (`1–1024`), `top_p` (`0.0–1.0]`), `repetition_penalty` (`1.0–2.0`), `repetition_window` (`1–1024`), `max_chars` (`64–512`)
  - `denoise` (bool, default `true`), `use_ref_codes` (bool, default `true`), `apply_watermark` (bool, optional)
  - `phoneme_dict` (`{"word": "IPA"}`, merged on top of the server phoneme dictionary)
  - `v3nano` optional knobs: `steps` (`1–64`), `cfg` (`0.0–10.0`), `sway` (`-2.0–2.0`), `seed` (int)

**Streaming notes:**
- `stream=true` with `stream_format="audio"` and `response_format="wav"` emits a 44-byte streaming WAV header (`0xFFFFFFFF` sizes) followed by PCM16 chunks.
- `stream=true` with `stream_format="sse"` emits `text/event-stream` lines:
  - `data: {"type":"speech.audio.delta","audio":"<base64>"}`
  - `data: {"type":"speech.audio.done","usage":{"output_samples":N,"sample_rate":48000,"seconds":...}}`
- Returns `429` if concurrent GPU streams reach `VIENEU_MAX_STREAMS`.

```bash
curl -sS http://127.0.0.1:8004/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "Xin chào! [cười] Hôm nay trời đẹp quá.",
    "voice": "Thục Đoan",
    "sample_rate": 48000,
    "temperature": 0.8,
    "phoneme_dict": {"VieNeu": "viˈiːnuː"}
  }' -o out.wav
```

### `POST /tts`
Xiaozhi `index_stream` endpoint (`format="pcm"` by default). Accepts `text`, `character`, `format` (`"pcm"` | `"wav"`), `speed`, `ref_audio`, `ref_audio_base64`, `stream` (`bool`), and all advanced inference options above.

---

## Batch & Multi-Speaker Conversation

### `POST /v1/audio/speech/batch`
Synthesizes `inputs` (`1–100` strings, combined character limit `VIENEU_MAX_BATCH_CHARS` -> `413` if exceeded) for a shared `voice` or `ref_audio`/`ref_audio_base64` using `infer_batch()`. Requested `batch_size` is clamped to `VIENEU_MAX_BATCH_SIZE`.

```bash
curl -sS http://127.0.0.1:8004/v1/audio/speech/batch \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": ["Câu thứ nhất [cười]", "Câu thứ hai [thở dài]"],
    "voice": "Thục Đoan",
    "batch_size": 16,
    "response_format": "wav"
  }'
```

Returns JSON with `count`, `sample_rate`, `synthesis_ms`, `total_audio_duration_sec`, `realtime_factor`, and `items` (`index`, `text`, `audio_base64`, `audio_bytes`, `audio_duration_sec`).

### `POST /v1/audio/conversation`
Synthesizes a multi-speaker dialogue (`turns`: `1–100` items, combined character limit `VIENEU_MAX_BATCH_CHARS` -> `413` if exceeded), grouping repeated voices for batch acceleration (with `batch_size` clamped to `VIENEU_MAX_BATCH_SIZE`) while preserving turn order, and stitches turns with silence (`pause_ms` or `default_pause_ms`, default `350` ms). Repeated `ref_audio_base64` clips across turns are deduplicated by SHA-256; total unique decoded clone audio across turns is capped at `2 × VIENEU_MAX_UPLOAD_MB` (`413` if exceeded).

```bash
curl -sS http://127.0.0.1:8004/v1/audio/conversation \
  -H "Content-Type: application/json" \
  -d '{
    "turns": [
      {"voice": "Thục Đoan", "text": "Xin chào! [cười]"},
      {"voice": "Minh Đức", "text": "Chào bạn, rất vui được gặp.", "pause_ms": 250}
    ],
    "default_pause_ms": 350,
    "sample_rate": 48000,
    "response_format": "wav"
  }' -o conversation.wav
```

---

## Voice Library & Denoise

### `GET /v1/voices`
Lists all preset voices (`source: "preset"`) and enrolled custom voices (`source: "custom"`).

### `POST /v1/voices`
Enrolls a new custom voice (`201 Created`) via either `multipart/form-data` (`name`, `file`, optional `description`, `denoise`, `persist`) or JSON (`name`, `ref_audio` / `ref_audio_base64`, optional `description`, `denoise`, `persist`).
- `409` if `name` collides with a built-in preset voice.
- `429` if custom voices reach `VIENEU_MAX_CUSTOM_VOICES` (or admission queue is full).
- `413` if uploaded/base64 audio or JSON `Content-Length` exceeds limits.
- `400` if `name` does not match `1–64` alphanumeric/space/`.`/`-`/`_` characters, or `description` exceeds 128 chars.
- `501` for `multipart/form-data` only if `python-multipart` is not installed (JSON `ref_audio_base64` works without it).

### `DELETE /v1/voices/{voice_name}`
Deletes an enrolled custom voice (`?persist=true` by default). Built-in presets return `400`; unknown custom voices return `404`.

### `POST /v1/audio/denoise`
Cleans a noisy audio clip (`multipart/form-data` `file` or JSON `ref_audio` / `ref_audio_base64`) and returns a `44100` Hz mono `audio/wav` response.

---

## Phoneme Dictionary

### `GET /v1/phoneme-dict`
Returns `{"count": N, "entries": {"word": "IPA"}}`.

### `PUT /v1/phoneme-dict`
Updates (`replace=false`) or replaces (`replace=true`) server-wide IPA overrides (capped at `VIENEU_MAX_PHONEME_DICT_ENTRIES`; returns `413` if exceeded):

```bash
curl -sS -X PUT http://127.0.0.1:8004/v1/phoneme-dict \
  -H "Content-Type: application/json" \
  -d '{"entries": {"VieNeu": "viˈiːnuː"}, "replace": false}'
```

---

## Benchmark

### `POST /benchmark` & `GET /benchmark/last`
Runs or returns the latest benchmark (`benchmarks/latest.json`). Accepts `text`, `texts` (up to `50` items), `voice`, `format`, `speed`, `sample_rate`, and `cold_start`.
