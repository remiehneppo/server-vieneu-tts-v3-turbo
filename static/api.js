import { blobToBase64 } from "./audio.js";

const API_KEY_STORAGE = "vieneu_api_key";

export function getApiKey() {
  try {
    return sessionStorage.getItem(API_KEY_STORAGE) || "";
  } catch {
    return "";
  }
}

export function setApiKey(value) {
  try {
    if (value) {
      sessionStorage.setItem(API_KEY_STORAGE, value);
    } else {
      sessionStorage.removeItem(API_KEY_STORAGE);
    }
  } catch {
    // Ignore storage restriction
  }
}

function authHeaders(extra = {}) {
  const headers = { ...extra };
  const key = getApiKey();
  if (key) {
    headers.Authorization = `Bearer ${key}`;
  }
  return headers;
}

async function parseError(response) {
  let msg = `HTTP ${response.status}`;
  try {
    const text = await response.text();
    if (text) {
      try {
        const data = JSON.parse(text);
        if (data && data.detail) {
          msg = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
        } else {
          msg = text;
        }
      } catch {
        msg = text;
      }
    }
  } catch {
    // Keep HTTP status fallback
  }
  const err = new Error(msg);
  err.status = response.status;
  return err;
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, {
    ...options,
    headers: authHeaders(options.headers || {}),
  });
  if (!res.ok) {
    throw await parseError(res);
  }
  return res.json();
}

export function getHealth() {
  return fetchJson("/health");
}

export function getModels() {
  return fetchJson("/v1/models");
}

export function getVoices() {
  return fetchJson("/v1/voices");
}

export async function enrollVoice({ name, description, blob, denoise = true, persist = true }) {
  const base64 = await blobToBase64(blob);
  return fetchJson("/v1/voices", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name,
      description: description || "",
      ref_audio_base64: base64,
      denoise,
      persist,
    }),
  });
}

export function deleteVoice(name, persist = true) {
  const qs = `persist=${persist ? "true" : "false"}`;
  return fetchJson(`/v1/voices/${encodeURIComponent(name)}?${qs}`, {
    method: "DELETE",
  });
}

export async function denoiseAudio({ blob }) {
  const base64 = await blobToBase64(blob);
  const res = await fetch("/v1/audio/denoise", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ ref_audio_base64: base64 }),
  });
  if (!res.ok) {
    throw await parseError(res);
  }
  return {
    blob: await res.blob(),
    sampleRate: Number(res.headers.get("X-Sample-Rate") || "44100"),
  };
}

export async function speechSync(endpoint, payload, signal) {
  const t0 = performance.now();
  const res = await fetch(endpoint, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    throw await parseError(res);
  }
  const blob = await res.blob();
  return {
    blob,
    elapsedMs: performance.now() - t0,
    sampleRate: Number(res.headers.get("X-Sample-Rate") || payload.sample_rate || 48000),
    synthesisMs: Number(res.headers.get("X-Synthesis-Ms") || 0) || null,
    ignored: res.headers.get("X-VieNeu-Ignored") || "",
    requestId: res.headers.get("X-Request-Id") || "",
  };
}

export async function speechStreamAudio(endpoint, payload, { signal, onChunk, onMeta }) {
  const t0 = performance.now();
  const res = await fetch(endpoint, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    throw await parseError(res);
  }

  const sampleRate = Number(res.headers.get("X-Sample-Rate") || payload.sample_rate || 48000);
  const ignored = res.headers.get("X-VieNeu-Ignored") || "";
  const requestId = res.headers.get("X-Request-Id") || "";
  const synthesisMs = Number(res.headers.get("X-Synthesis-Ms") || 0) || null;
  if (onMeta) {
    onMeta({ sampleRate, ignored, requestId });
  }

  const reader = res.body.getReader();
  const fmt = (payload.response_format || payload.format || "wav").toLowerCase();
  let headerSkipped = fmt !== "wav";
  let headerBuffer = new Uint8Array(0);
  let ttfaMs = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    if (!value || value.length === 0) continue;

    let pcmChunk = value;
    if (!headerSkipped) {
      const merged = new Uint8Array(headerBuffer.length + value.length);
      merged.set(headerBuffer, 0);
      merged.set(value, headerBuffer.length);
      if (merged.length < 44) {
        headerBuffer = merged;
        continue;
      }
      pcmChunk = merged.slice(44);
      headerSkipped = true;
      headerBuffer = new Uint8Array(0);
    }

    if (pcmChunk.length > 0) {
      if (ttfaMs === null) {
        ttfaMs = performance.now() - t0;
      }
      onChunk(pcmChunk, ttfaMs);
    }
  }

  return {
    ttfaMs,
    elapsedMs: performance.now() - t0,
    sampleRate,
    ignored,
    requestId,
    synthesisMs,
  };
}

export async function speechStreamSSE(payload, { signal, onDelta, onDone, onMeta }) {
  const t0 = performance.now();
  const res = await fetch("/v1/audio/speech", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    throw await parseError(res);
  }

  const sampleRate = Number(res.headers.get("X-Sample-Rate") || payload.sample_rate || 48000);
  const ignored = res.headers.get("X-VieNeu-Ignored") || "";
  const requestId = res.headers.get("X-Request-Id") || "";
  const synthesisMs = Number(res.headers.get("X-Synthesis-Ms") || 0) || null;
  if (onMeta) {
    onMeta({ sampleRate, ignored, requestId });
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  const fmt = (payload.response_format || "wav").toLowerCase();
  let skipHeaderRemaining = fmt === "wav" ? 44 : 0;
  let buffer = "";
  let ttfaMs = null;
  let donePayload = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIndex;
    while ((sepIndex = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, sepIndex);
      buffer = buffer.slice(sepIndex + 2);
      for (const line of block.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        const event = JSON.parse(line.slice(6));
        if (event.type === "speech.audio.delta" && event.audio) {
          const bin = atob(event.audio);
          const bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) {
            bytes[i] = bin.charCodeAt(i);
          }
          let pcmBytes = bytes;
          if (skipHeaderRemaining > 0) {
            if (pcmBytes.length <= skipHeaderRemaining) {
              skipHeaderRemaining -= pcmBytes.length;
              continue;
            }
            pcmBytes = pcmBytes.slice(skipHeaderRemaining);
            skipHeaderRemaining = 0;
          }
          if (pcmBytes.length > 0) {
            if (ttfaMs === null) {
              ttfaMs = performance.now() - t0;
            }
            onDelta(pcmBytes, ttfaMs);
          }
        } else if (event.type === "speech.audio.done") {
          donePayload = event;
          if (onDone) onDone(event);
        }
      }
    }
  }

  return {
    ttfaMs,
    elapsedMs: performance.now() - t0,
    sampleRate,
    ignored,
    requestId,
    synthesisMs,
    donePayload,
  };
}

export function speechBatch(payload, signal) {
  return fetchJson("/v1/audio/speech/batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}

export async function speechConversation(payload, signal) {
  const t0 = performance.now();
  const res = await fetch("/v1/audio/conversation", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    throw await parseError(res);
  }
  return {
    blob: await res.blob(),
    elapsedMs: performance.now() - t0,
    sampleRate: Number(res.headers.get("X-Sample-Rate") || payload.sample_rate || 48000),
    synthesisMs: Number(res.headers.get("X-Synthesis-Ms") || 0) || null,
    turnCount: Number(res.headers.get("X-Turn-Count") || payload.turns.length),
    requestId: res.headers.get("X-Request-Id") || "",
  };
}

export function getPhonemeDict() {
  return fetchJson("/v1/phoneme-dict");
}

export function putPhonemeDict(entries, replace = true) {
  return fetchJson("/v1/phoneme-dict", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ entries, replace }),
  });
}

export function runBenchmark(payload, signal) {
  return fetchJson("/benchmark", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}

export function getLastBenchmark() {
  return fetchJson("/benchmark/last");
}

/* -------------------------------------------------------------------------- */
/* Developer API Inspector Helpers                                            */
/* -------------------------------------------------------------------------- */

function sanitizeValue(value) {
  if (Array.isArray(value)) {
    return value.map((item) => sanitizeValue(item));
  }
  if (value && typeof value === "object") {
    const out = {};
    for (const [key, val] of Object.entries(value)) {
      if (val === undefined) continue;
      if (key === "ref_audio_base64" && typeof val === "string" && val.length > 0) {
        out[key] = "<BASE64_AUDIO_DATA>";
      } else {
        out[key] = sanitizeValue(val);
      }
    }
    return out;
  }
  return value;
}

export function sanitizePayloadForDisplay(payload) {
  return sanitizeValue(payload || {});
}

function shellEscapeSingle(text) {
  return String(text).replaceAll("'", "'\\''");
}

export function buildCurlSnippet(endpoint, payload, { includeAuth = false } = {}) {
  const origin = typeof window !== "undefined" && window.location?.origin
    ? window.location.origin
    : "http://127.0.0.1:8004";
  const cleanPayload = sanitizePayloadForDisplay(payload);
  const isStreaming = Boolean(cleanPayload.stream || cleanPayload.stream_format === "sse");
  const isBinaryAudio = ["/v1/audio/speech", "/tts", "/v1/audio/conversation"].includes(endpoint);
  const fmt = (cleanPayload.response_format || cleanPayload.format || (endpoint === "/tts" ? "pcm" : "wav")).toLowerCase();

  const lines = [`curl -sS${isStreaming ? " -N" : ""} ${origin}${endpoint} \\`];
  if (includeAuth || getApiKey()) {
    lines.push('  -H "Authorization: Bearer $TTS_API_KEY" \\');
  }
  lines.push('  -H "Content-Type: application/json" \\');
  const jsonBody = JSON.stringify(cleanPayload, null, 2);
  const suffix = isBinaryAudio && cleanPayload.stream_format !== "sse" ? ` -o output.${fmt}` : "";
  lines.push(`  -d '${shellEscapeSingle(jsonBody)}'${suffix}`);
  return lines.join("\n");
}
