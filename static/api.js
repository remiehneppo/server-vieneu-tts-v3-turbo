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
    if (!text) return msg;
    const data = JSON.parse(text);
    if (data && data.detail) {
      return typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    }
    return text;
  } catch {
    return msg;
  }
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, {
    ...options,
    headers: authHeaders(options.headers || {}),
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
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
  if (blob instanceof File) {
    const form = new FormData();
    form.append("name", name);
    form.append("description", description || "");
    form.append("denoise", String(denoise));
    form.append("persist", String(persist));
    form.append("file", blob);
    const res = await fetch("/v1/voices", {
      method: "POST",
      headers: authHeaders(),
      body: form,
    });
    if (res.ok) return res.json();
    if (res.status !== 501) {
      throw new Error(await parseError(res));
    }
  }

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

export function deleteVoice(name) {
  return fetchJson(`/v1/voices/${encodeURIComponent(name)}`, {
    method: "DELETE",
  });
}

export async function denoiseAudio({ blob }) {
  if (blob instanceof File) {
    const form = new FormData();
    form.append("file", blob);
    const res = await fetch("/v1/audio/denoise", {
      method: "POST",
      headers: authHeaders(),
      body: form,
    });
    if (res.ok) {
      return {
        blob: await res.blob(),
        sampleRate: Number(res.headers.get("X-Sample-Rate") || "44100"),
      };
    }
    if (res.status !== 501) {
      throw new Error(await parseError(res));
    }
  }

  const base64 = await blobToBase64(blob);
  const res = await fetch("/v1/audio/denoise", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ ref_audio_base64: base64 }),
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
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
    throw new Error(await parseError(res));
  }
  const blob = await res.blob();
  return {
    blob,
    elapsedMs: performance.now() - t0,
    sampleRate: Number(res.headers.get("X-Sample-Rate") || payload.sample_rate || 48000),
    synthesisMs: Number(res.headers.get("X-Synthesis-Ms") || 0) || null,
    ignored: res.headers.get("X-VieNeu-Ignored") || "",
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
    throw new Error(await parseError(res));
  }

  const sampleRate = Number(res.headers.get("X-Sample-Rate") || payload.sample_rate || 48000);
  const ignored = res.headers.get("X-VieNeu-Ignored") || "";
  if (onMeta) {
    onMeta({ sampleRate, ignored });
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
    throw new Error(await parseError(res));
  }

  const sampleRate = Number(res.headers.get("X-Sample-Rate") || payload.sample_rate || 48000);
  const ignored = res.headers.get("X-VieNeu-Ignored") || "";
  if (onMeta) {
    onMeta({ sampleRate, ignored });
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
    throw new Error(await parseError(res));
  }
  return {
    blob: await res.blob(),
    elapsedMs: performance.now() - t0,
    sampleRate: Number(res.headers.get("X-Sample-Rate") || payload.sample_rate || 48000),
    synthesisMs: Number(res.headers.get("X-Synthesis-Ms") || 0) || null,
    turnCount: Number(res.headers.get("X-Turn-Count") || payload.turns.length),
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
