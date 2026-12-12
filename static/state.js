import * as api from "./api.js";
import { MicRecorder } from "./audio.js";

export const state = {
  // Server metadata
  voices: [],
  health: null,
  models: null,
  phonemeDict: {},
  phonemeDirty: false,
  phonemeAuthRequired: false,
  lastBenchmark: null,

  // Tab 1: Speech Studio
  endpoint: "/v1/audio/speech",
  delivery: "sync",
  voiceFilter: "all",
  voiceGenderFilter: "all",
  selectedVoice: "",
  cloneBlob: null,
  cloneName: "",
  clonePreviewUrl: null,
  abortController: null,
  activePlayer: null,
  speechDownloadUrl: null,
  speechPlaybackUrl: null,
  history: [],

  // Tab 2: Conversation
  turns: [],
  convAbortController: null,
  convDownloadUrl: null,
  convPlaybackUrl: null,

  // Tab 3: Batch
  batchAbortController: null,
  batchCloneBlob: null,
  batchCloneName: "",
  batchObjectUrls: [],
  batchPlayQueueActive: false,

  // Tab 4: Voices & Denoise
  libraryFilter: "all",
  libraryRegionFilter: "all",
  enrollBlob: null,
  enrollPreviewUrl: null,
  denoiseBlob: null,
  denoiseCleanBlob: null,
  denoiseOrigUrl: null,
  denoiseCleanUrl: null,
  pendingDeleteVoice: null,

  // Shared preview cache
  voicePreviewCache: new Map(),
  activePreviewAudio: null,
  activePreviewBtn: null,
  activeTab: "speech",
};

export const uiHooks = {
  switchTab: null,
  openApiKeyPopover: null,
  openApiInspector: null,
  openTuningDrawer: null,
  themeListeners: [],
  inspectHandlers: {},
  refreshServerState: null,
  selectSpeechVoice: null,
  setSpeechCloneClip: null,
  preloadEnrollClip: null,
  getSpeechSamplingOptions: null,
};

export const $ = (id) => document.getElementById(id);

export function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return "-";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatSeconds(sec) {
  const safe = Math.max(0, Math.floor(Number(sec) || 0));
  const mins = String(Math.floor(safe / 60)).padStart(2, "0");
  const secs = String(safe % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

const REGION_MAP = {
  north: "Miền Bắc",
  central: "Miền Trung",
  south: "Miền Nam",
};

const GENDER_MAP = {
  male: "Nam",
  female: "Nữ",
};

export function formatRegion(code) {
  return REGION_MAP[code] || code || "-";
}

export function formatGender(code) {
  return GENDER_MAP[code] || code || "-";
}

export function voiceDisplayMeta(voice) {
  if (!voice) return "";
  const parts = [
    voice.source === "custom" ? "Custom Clone" : "Preset",
    formatRegion(voice.region) !== "-" ? formatRegion(voice.region) : "",
    formatGender(voice.gender) !== "-" ? formatGender(voice.gender) : "",
    voice.description || "",
  ].filter(Boolean);
  return parts.join(" · ");
}

export function showToast(message, variant = "info") {
  const region = $("toast-region");
  if (!region) return;
  const el = document.createElement("div");
  const icon = variant === "error" ? "✕" : variant === "warn" ? "!" : "✓";
  el.className =
    "toast" +
    (variant === "error"
      ? " toast-err"
      : variant === "warn"
      ? " toast-warn"
      : "");
  const iconSpan = document.createElement("span");
  iconSpan.className = "toast-icon";
  iconSpan.setAttribute("aria-hidden", "true");
  iconSpan.textContent = icon;
  const msgSpan = document.createElement("span");
  msgSpan.textContent = message;
  el.append(iconSpan, msgSpan);
  region.appendChild(el);
  setTimeout(() => {
    el.remove();
  }, 4200);
}

export function insertAtCursor(el, token) {
  if (!el) return;
  const start = el.selectionStart ?? el.value.length;
  const end = el.selectionEnd ?? el.value.length;
  const before = el.value.slice(0, start);
  const after = el.value.slice(end);
  const prefix = before && !before.endsWith(" ") && !before.endsWith("\n") ? " " : "";
  const suffix = after && !after.startsWith(" ") && !after.startsWith("\n") ? " " : "";
  const insertion = `${prefix}${token}${suffix}`;
  el.value = before + insertion + after;
  const pos = before.length + insertion.length;
  el.focus();
  el.setSelectionRange(pos, pos);
  el.dispatchEvent(new Event("input", { bubbles: true }));
}

export function populateSampleRateSelect(selectEl, rates, defaultRate = 48000) {
  if (!selectEl) return;
  const list = Array.isArray(rates) && rates.length > 0
    ? [...rates].sort((a, b) => b - a)
    : [48000, 44100, 24000, 22050, 16000, 8000];
  const prev = Number(selectEl.value);
  const target = list.includes(prev) ? prev : list.includes(defaultRate) ? defaultRate : list[0];

  selectEl.innerHTML = list
    .map((sr) => {
      let note = "";
      if (sr === 48000) note = " (Gốc v3 Turbo)";
      else if (sr === 24000) note = " (Xiaozhi)";
      return `<option value="${sr}">${sr} Hz${note}</option>`;
    })
    .join("");
  selectEl.value = String(target);
}

export function setFieldError(inputEl, errorEl, message) {
  if (!inputEl || !errorEl) return;
  if (message) {
    inputEl.setAttribute("aria-invalid", "true");
    errorEl.textContent = message;
    errorEl.hidden = false;
  } else {
    inputEl.removeAttribute("aria-invalid");
    errorEl.textContent = "";
    errorEl.hidden = true;
  }
}

export function bindDropzone(zoneEl, inputEl, onFile) {
  if (!zoneEl || !inputEl) return;
  const openPicker = (ev) => {
    if (ev.target.closest("button, a, input, label")) return;
    inputEl.click();
  };
  zoneEl.addEventListener("click", openPicker);
  zoneEl.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      inputEl.click();
    }
  });
  zoneEl.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    zoneEl.classList.add("is-dragover");
  });
  zoneEl.addEventListener("dragleave", () => {
    zoneEl.classList.remove("is-dragover");
  });
  zoneEl.addEventListener("drop", (ev) => {
    ev.preventDefault();
    zoneEl.classList.remove("is-dragover");
    const file = ev.dataTransfer?.files?.[0];
    if (file) onFile(file);
  });
}

export function bindMicButton(btnEl, { onRecorded, statusEl } = {}) {
  if (!btnEl) return;
  let recorder = null;
  const defaultLabel = btnEl.dataset.defaultLabel || btnEl.textContent.trim() || "Ghi âm micro";
  btnEl.dataset.defaultLabel = defaultLabel;

  btnEl.addEventListener("click", async () => {
    if (!recorder) {
      try {
        recorder = new MicRecorder();
        btnEl.setAttribute("aria-pressed", "true");
        btnEl.classList.add("btn-danger");
        await recorder.start({
          onTick: (sec) => {
            btnEl.textContent = `Dừng ghi (${formatSeconds(sec)})`;
            if (statusEl) {
              const hint = sec >= 3 && sec <= 8 ? " · Đạt chuẩn 3-8s" : sec > 8 ? " · Đã đủ dài" : " · Cần 3-8s";
              statusEl.textContent = `Đang ghi ${formatSeconds(sec)}${hint}`;
            }
          },
        });
      } catch (err) {
        recorder = null;
        btnEl.setAttribute("aria-pressed", "false");
        btnEl.classList.remove("btn-danger");
        btnEl.textContent = defaultLabel;
        showToast(`Không mở được micro: ${err.message}`, "error");
      }
    } else {
      const wavBlob = await recorder.stop();
      recorder = null;
      btnEl.setAttribute("aria-pressed", "false");
      btnEl.classList.remove("btn-danger");
      btnEl.textContent = defaultLabel;
      if (typeof onRecorded === "function") {
        onRecorded(wavBlob);
      }
    }
  });
}

export function stopActivePreview() {
  if (state.activePreviewAudio) {
    try {
      state.activePreviewAudio.pause();
      state.activePreviewAudio.currentTime = 0;
    } catch {
      // Ignore audio reset errors
    }
    state.activePreviewAudio = null;
  }
  if (state.activePreviewBtn) {
    state.activePreviewBtn.textContent = state.activePreviewBtn.dataset.idleLabel || "Nghe thử";
    state.activePreviewBtn.setAttribute("aria-pressed", "false");
    state.activePreviewBtn = null;
  }
}

export async function previewVoice(voiceName, triggerBtn) {
  if (!voiceName) return;

  if (state.activePreviewBtn === triggerBtn && state.activePreviewAudio) {
    stopActivePreview();
    return;
  }
  stopActivePreview();

  if (triggerBtn) {
    triggerBtn.dataset.idleLabel = triggerBtn.dataset.idleLabel || triggerBtn.textContent.trim();
    triggerBtn.disabled = true;
    triggerBtn.textContent = "Đang tải...";
  }

  try {
    let url = state.voicePreviewCache.get(voiceName);
    if (!url) {
      const res = await api.speechSync("/v1/audio/speech", {
        model: state.health?.model || "vieneu-v3-turbo",
        input: "Xin chào, đây là giọng đọc mẫu của hệ thống VieNeu.",
        voice: voiceName,
        response_format: "wav",
        sample_rate: 24000,
      });
      url = URL.createObjectURL(res.blob);
      state.voicePreviewCache.set(voiceName, url);
    }

    const audio = new Audio(url);
    state.activePreviewAudio = audio;
    state.activePreviewBtn = triggerBtn || null;
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.textContent = "Dừng";
      triggerBtn.setAttribute("aria-pressed", "true");
    }

    const cleanup = () => {
      if (state.activePreviewAudio === audio) {
        stopActivePreview();
      }
    };
    audio.addEventListener("ended", cleanup, { once: true });
    audio.addEventListener("error", cleanup, { once: true });
    await audio.play().catch(() => {
      cleanup();
    });
  } catch (err) {
    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.textContent = triggerBtn.dataset.idleLabel || "Nghe thử";
      triggerBtn.setAttribute("aria-pressed", "false");
    }
    showToast(`Không phát thử được "${voiceName}": ${err.message}`, "error");
  }
}

export function revokeUrlPair(downloadKey, playbackKey) {
  const dl = state[downloadKey];
  const pb = state[playbackKey];
  if (dl) URL.revokeObjectURL(dl);
  if (pb && pb !== dl) URL.revokeObjectURL(pb);
  state[downloadKey] = null;
  state[playbackKey] = null;
}

export function revokeAllObjectUrls() {
  stopActivePreview();
  revokeUrlPair("speechDownloadUrl", "speechPlaybackUrl");
  revokeUrlPair("convDownloadUrl", "convPlaybackUrl");
  for (const key of ["clonePreviewUrl", "enrollPreviewUrl", "denoiseOrigUrl", "denoiseCleanUrl"]) {
    if (state[key]) {
      URL.revokeObjectURL(state[key]);
      state[key] = null;
    }
  }
  for (const item of state.history) {
    if (item.downloadUrl) URL.revokeObjectURL(item.downloadUrl);
    if (item.playbackUrl && item.playbackUrl !== item.downloadUrl) URL.revokeObjectURL(item.playbackUrl);
  }
  state.history = [];
  for (const url of state.batchObjectUrls) {
    URL.revokeObjectURL(url);
  }
  state.batchObjectUrls = [];
  for (const url of state.voicePreviewCache.values()) {
    URL.revokeObjectURL(url);
  }
  state.voicePreviewCache.clear();
  if (state.activePlayer) {
    state.activePlayer.stop();
    state.activePlayer = null;
  }
}
