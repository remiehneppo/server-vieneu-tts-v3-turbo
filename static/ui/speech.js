import * as api from "../api.js";
import {
  AudioTransportController,
  RealtimePcmPlayer,
  blobToBase64,
  createPlayableAudioBlob,
} from "../audio.js";
import {
  $,
  bindDropzone,
  bindMicButton,
  escapeHtml,
  formatBytes,
  formatGender,
  formatRegion,
  insertAtCursor,
  populateSampleRateSelect,
  previewVoice,
  revokeUrlPair,
  setFieldError,
  showToast,
  state,
  uiHooks,
  voiceDisplayMeta,
} from "../state.js";

const DEFAULT_INFERENCE = {
  temperature: 0.8,
  top_k: 25,
  top_p: 0.95,
  repetition_penalty: 1.2,
  repetition_window: "",
  max_chars: 256,
  speed: 1.0,
  steps: "",
  cfg: "",
  sway: "",
  seed: "",
};

const INFERENCE_PRESETS = {
  balanced: { ...DEFAULT_INFERENCE },
  news: { ...DEFAULT_INFERENCE, temperature: 0.6, top_k: 20, top_p: 0.9, repetition_penalty: 1.25 },
  story: { ...DEFAULT_INFERENCE, temperature: 0.95, top_k: 35, top_p: 0.96, repetition_penalty: 1.15 },
};

let transport = null;
let serverWatermarkDefault = true;
let streamFinishTimer = null;
let streamFinishResolve = null;

function voiceInitials(name) {
  const words = String(name || "").trim().split(/\s+/).filter(Boolean);
  if (words.length === 0) return "VN";
  if (words.length === 1) return words[0].slice(0, 2).toUpperCase();
  return `${words[0][0]}${words[words.length - 1][0]}`.toUpperCase();
}

function updateSpeechSpecPill() {
  const pill = $("speech-spec-pill");
  if (!pill) return;
  const fmt = ($("opt-format")?.value || "wav").toUpperCase();
  const sr = $("opt-sample-rate")?.value || "48000";
  pill.textContent = `${state.endpoint} · ${fmt} · ${sr} Hz`;
}

function setTransportLed(mode) {
  const led = $("transport-led");
  if (!led) return;
  led.className =
    mode === "active"
      ? "led led-amber"
      : mode === "ok"
      ? "led led-ok"
      : mode === "err"
      ? "led led-err"
      : "led led-idle";
}

function clearStreamFinishWait() {
  if (streamFinishTimer) {
    clearTimeout(streamFinishTimer);
    streamFinishTimer = null;
  }
  if (streamFinishResolve) {
    const res = streamFinishResolve;
    streamFinishResolve = null;
    res(false);
  }
}

export function getVisualizer() {
  return transport?.visualizer || null;
}

export function renderEmotionTags() {
  const bar = $("emotion-tag-bar");
  if (!bar) return;
  const tags =
    state.models?.emotion_tags && state.models.emotion_tags.length > 0
      ? state.models.emotion_tags
      : [
          { tag: "[cười]", aliases: ["[cuoi]", "[chuckle]"], description: "Tiếng cười / bật cười" },
          { tag: "[thở dài]", aliases: ["[tho dai]", "[sigh]"], description: "Tiếng thở dài" },
          { tag: "[hắng giọng]", aliases: ["[hang giong]", "[clear throat]"], description: "Tiếng hắng giọng" },
        ];

  bar.innerHTML =
    `<span class="section-sub">Chèn thẻ:</span>` +
    tags
      .map((item) => {
        const aliases = Array.isArray(item.aliases) && item.aliases.length > 0
          ? ` (${item.aliases.join(", ")})`
          : "";
        return `<button type="button" class="chip" data-tag="${escapeHtml(item.tag)}" title="${escapeHtml(
          `${item.description || item.tag}${aliases}`
        )}">${escapeHtml(item.tag)}</button>`;
      })
      .join("");
}

function filteredSpeechVoices() {
  const query = ($("voice-search")?.value || "").trim().toLowerCase();
  return state.voices.filter((v) => {
    if (state.voiceFilter === "custom" && v.source !== "custom") return false;
    if (["north", "central", "south"].includes(state.voiceFilter) && v.region !== state.voiceFilter) {
      return false;
    }
    if (state.voiceGenderFilter !== "all" && v.gender !== state.voiceGenderFilter) {
      return false;
    }
    if (!query) return true;
    const hay = `${v.name} ${v.label || ""} ${v.region || ""} ${v.gender || ""} ${v.description || ""}`.toLowerCase();
    return hay.includes(query);
  });
}

function updateVoiceMeta() {
  const metaEl = $("speech-voice-meta");
  const nameEl = $("active-voice-name");
  const avatarEl = $("active-voice-avatar");
  const srcPill = $("active-voice-source-pill");
  const previewBtn = $("active-voice-preview-btn");
  const selected = state.voices.find((v) => v.name === state.selectedVoice);

  if (!selected) {
    if (nameEl) nameEl.textContent = "Chưa chọn giọng";
    if (avatarEl) avatarEl.textContent = "--";
    if (srcPill) srcPill.hidden = true;
    if (previewBtn) previewBtn.disabled = true;
    if (metaEl) metaEl.textContent = "Chưa có giọng được chọn.";
    return;
  }

  if (nameEl) nameEl.textContent = selected.name;
  if (avatarEl) avatarEl.textContent = voiceInitials(selected.name);
  if (srcPill) {
    srcPill.hidden = false;
    srcPill.textContent = selected.source === "custom" ? "Custom" : "Preset";
    srcPill.className = selected.source === "custom" ? "pill pill-accent" : "pill";
  }
  if (previewBtn) previewBtn.disabled = false;
  if (metaEl) metaEl.textContent = voiceDisplayMeta(selected);
}

export function selectSpeechVoice(name) {
  state.selectedVoice = name || "";
  const select = $("speech-voice");
  if (select && Array.from(select.options).some((o) => o.value === state.selectedVoice)) {
    select.value = state.selectedVoice;
  }
  const listEl = $("voice-list");
  if (listEl) {
    listEl.querySelectorAll(".voice-item").forEach((row) => {
      const active = row.dataset.voiceName === state.selectedVoice;
      row.setAttribute("aria-selected", String(active));
      const chooseBtn = row.querySelector("[data-choose-voice]");
      if (chooseBtn) {
        chooseBtn.setAttribute("aria-pressed", String(active));
      }
    });
  }
  updateVoiceMeta();
}

export function renderSpeechVoices() {
  const select = $("speech-voice");
  const listEl = $("voice-list");
  const badge = $("voice-count-badge");
  if (!select || !listEl) return;

  const list = filteredSpeechVoices();
  const prev = state.selectedVoice || select.value;

  select.innerHTML = "";
  if (list.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "Không có giọng khớp bộ lọc";
    select.appendChild(opt);
    state.selectedVoice = "";
    listEl.innerHTML = `<div class="empty-state">Không tìm thấy giọng đọc phù hợp bộ lọc.</div>`;
  } else {
    for (const v of list) {
      const opt = document.createElement("option");
      opt.value = v.name;
      const prefix = v.source === "custom" ? "[Custom] " : "";
      opt.textContent = `${prefix}${v.label || v.name}`;
      select.appendChild(opt);
    }

    const match =
      list.find((v) => v.name === prev) ||
      list.find((v) => v.name === "Thục Đoan") ||
      list[0];
    state.selectedVoice = match.name;
    select.value = match.name;

    listEl.innerHTML = list
      .map((v) => {
        const active = v.name === state.selectedVoice;
        const isCustom = v.source === "custom";
        const tags = [
          formatRegion(v.region) !== "-" ? formatRegion(v.region) : null,
          formatGender(v.gender) !== "-" ? formatGender(v.gender) : null,
          v.description || null,
        ]
          .filter(Boolean)
          .join(" · ");
        return `
          <div class="voice-item" role="option" aria-selected="${active}" data-voice-name="${escapeHtml(v.name)}">
            <button type="button" class="voice-item-main" data-choose-voice="${escapeHtml(v.name)}" aria-pressed="${active}">
              <span class="voice-item-title">
                <span>${escapeHtml(v.name)}</span>
                ${
                  isCustom
                    ? `<span class="pill pill-accent">Custom</span>`
                    : `<span class="pill">Preset</span>`
                }
              </span>
              <span class="voice-item-sub">${escapeHtml(tags || v.label || "Giọng chuẩn")}</span>
            </button>
            <button type="button" class="btn btn-sm" data-preview-voice="${escapeHtml(v.name)}" aria-pressed="false" aria-label="Nghe thử giọng ${escapeHtml(v.name)}">Nghe thử</button>
          </div>`;
      })
      .join("");

    listEl.querySelectorAll("[data-choose-voice]").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectSpeechVoice(btn.dataset.chooseVoice);
      });
    });

    listEl.querySelectorAll("[data-preview-voice]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        previewVoice(btn.dataset.previewVoice, btn);
      });
    });
  }

  if (badge) {
    badge.textContent = String(list.length);
  }
  updateVoiceMeta();
}

export function setSpeechCloneClip(blob, name) {
  if (state.clonePreviewUrl) {
    URL.revokeObjectURL(state.clonePreviewUrl);
  }
  state.clonePreviewUrl = URL.createObjectURL(blob);
  state.cloneBlob = blob;
  state.cloneName = name;
  $("clone-clip-name").textContent = name;
  $("clone-clear-btn").disabled = false;
  $("clone-to-enroll-btn").disabled = false;
  $("clone-active-pill").hidden = false;
  const preview = $("clone-preview");
  preview.src = state.clonePreviewUrl;
  preview.hidden = false;
  const clonePanel = $("clone-panel");
  const cloneToggle = $("clone-panel-toggle");
  if (clonePanel) clonePanel.hidden = false;
  if (cloneToggle) cloneToggle.setAttribute("aria-expanded", "true");
}

export function clearSpeechCloneClip() {
  if (state.clonePreviewUrl) {
    URL.revokeObjectURL(state.clonePreviewUrl);
    state.clonePreviewUrl = null;
  }
  state.cloneBlob = null;
  state.cloneName = "";
  if ($("clone-file")) $("clone-file").value = "";
  if ($("clone-clip-name")) $("clone-clip-name").textContent = "Chưa chọn clip mẫu";
  if ($("clone-clear-btn")) $("clone-clear-btn").disabled = true;
  if ($("clone-to-enroll-btn")) $("clone-to-enroll-btn").disabled = true;
  if ($("clone-active-pill")) $("clone-active-pill").hidden = true;
  const preview = $("clone-preview");
  if (preview) {
    preview.removeAttribute("src");
    preview.hidden = true;
  }
}

function updateTextCounters() {
  const el = $("speech-text");
  const pill = $("speech-char-count");
  if (!el || !pill) return;
  const text = el.value;
  const chars = text.length;
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  pill.textContent = `${chars} ký tự · ${words} từ`;
  pill.className = chars > 18000 ? "pill pill-warn mono" : "pill mono";
  if (chars > 0) {
    setFieldError(el, $("speech-text-error"), "");
  }
}

function syncAdvancedOverrideBadge() {
  const badge = $("advanced-override-badge");
  if (!badge) return;
  let count = 0;
  if (Number($("opt-temperature").value) !== DEFAULT_INFERENCE.temperature) count++;
  if (Number($("opt-top-k").value) !== DEFAULT_INFERENCE.top_k) count++;
  if (Number($("opt-top-p").value) !== DEFAULT_INFERENCE.top_p) count++;
  if (Number($("opt-rep-penalty").value) !== DEFAULT_INFERENCE.repetition_penalty) count++;
  if ($("opt-rep-window").value.trim() !== "") count++;
  if (Number($("opt-max-chars").value) !== DEFAULT_INFERENCE.max_chars) count++;
  if ($("opt-watermark").checked !== serverWatermarkDefault) count++;
  if ($("opt-phoneme-json").value.trim() !== "") count++;
  if (Number($("opt-speed").value || 1) !== 1.0) count++;
  for (const id of ["opt-steps", "opt-cfg", "opt-sway", "opt-seed"]) {
    if ($(id).value.trim() !== "") count++;
  }
  badge.textContent = count > 0 ? `${count} tùy chỉnh` : "Mặc định";
  badge.className = count > 0 ? "pill pill-accent mono" : "pill mono";
}

function applySamplingPreset(key) {
  const p = INFERENCE_PRESETS[key] || DEFAULT_INFERENCE;
  $("opt-temperature").value = p.temperature;
  $("opt-temperature-range").value = p.temperature;
  $("opt-top-k").value = p.top_k;
  $("opt-top-p").value = p.top_p;
  $("opt-top-p-range").value = p.top_p;
  $("opt-rep-penalty").value = p.repetition_penalty;
  $("opt-rep-penalty-range").value = p.repetition_penalty;
  $("opt-rep-window").value = p.repetition_window;
  $("opt-max-chars").value = p.max_chars;
  if (key === "balanced") {
    $("opt-speed").value = p.speed;
    $("opt-steps").value = "";
    $("opt-cfg").value = "";
    $("opt-sway").value = "";
    $("opt-seed").value = "";
    $("opt-phoneme-json").value = "";
    $("opt-watermark").checked = serverWatermarkDefault;
    setFieldError($("opt-phoneme-json"), $("opt-phoneme-error"), "");
  }
  syncAdvancedOverrideBadge();
}

function bindRangePair(rangeId, numId) {
  const rangeEl = $(rangeId);
  const numEl = $(numId);
  if (!rangeEl || !numEl) return;
  rangeEl.addEventListener("input", () => {
    numEl.value = rangeEl.value;
    syncAdvancedOverrideBadge();
  });
  numEl.addEventListener("input", () => {
    const val = Number(numEl.value);
    if (!Number.isNaN(val)) rangeEl.value = String(val);
    syncAdvancedOverrideBadge();
  });
}

export function getSpeechSamplingOptions() {
  return {
    temperature: Number($("opt-temperature").value),
    top_k: Number($("opt-top-k").value),
    top_p: Number($("opt-top-p").value),
    repetition_penalty: Number($("opt-rep-penalty").value),
    max_chars: Number($("opt-max-chars").value),
    apply_watermark: $("opt-watermark").checked,
  };
}

export function buildSpeechPayload({ includeCloneData = true } = {}) {
  const textEl = $("speech-text");
  const text = textEl.value.trim();
  if (!text) {
    setFieldError(textEl, $("speech-text-error"), "Vui lòng nhập văn bản cần đọc trước khi tổng hợp.");
    textEl.focus();
    throw new Error("Vui lòng nhập văn bản cần đọc.");
  }
  setFieldError(textEl, $("speech-text-error"), "");

  let phonemeDict = null;
  const phonemeEl = $("opt-phoneme-json");
  const rawDict = phonemeEl.value.trim();
  if (rawDict) {
    try {
      const parsed = JSON.parse(rawDict);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        phonemeDict = parsed;
        setFieldError(phonemeEl, $("opt-phoneme-error"), "");
      } else {
        throw new Error("JSON phải là object {\"từ\": \"IPA\"}.");
      }
    } catch (err) {
      setFieldError(phonemeEl, $("opt-phoneme-error"), `JSON không hợp lệ: ${err.message}`);
      uiHooks.openTuningDrawer?.();
      phonemeEl.focus();
      throw new Error(`Phoneme dict JSON không hợp lệ: ${err.message}`);
    }
  } else {
    setFieldError(phonemeEl, $("opt-phoneme-error"), "");
  }

  const fmt = $("opt-format").value;
  const sampleRate = Number($("opt-sample-rate").value);
  const speed = Number($("opt-speed").value || 1.0);
  const isOpenAI = state.endpoint === "/v1/audio/speech";

  const payload = isOpenAI
    ? {
        model: state.health?.model || "vieneu-v3-turbo",
        input: text,
        voice: state.selectedVoice || $("speech-voice").value || undefined,
        response_format: fmt,
        speed,
        stream: state.delivery !== "sync",
        stream_format: state.delivery === "sse" ? "sse" : "audio",
      }
    : {
        text,
        character: state.selectedVoice || $("speech-voice").value || undefined,
        format: fmt,
        speed,
        stream: state.delivery !== "sync",
      };

  payload.sample_rate = sampleRate;
  payload.temperature = Number($("opt-temperature").value);
  payload.top_k = Number($("opt-top-k").value);
  payload.top_p = Number($("opt-top-p").value);
  payload.repetition_penalty = Number($("opt-rep-penalty").value);
  payload.max_chars = Number($("opt-max-chars").value);
  payload.apply_watermark = $("opt-watermark").checked;
  payload.denoise = $("clone-denoise").checked;
  payload.use_ref_codes = $("clone-use-ref-codes").checked;

  const repWindow = $("opt-rep-window").value.trim();
  if (repWindow) payload.repetition_window = Number(repWindow);
  if (phonemeDict) payload.phoneme_dict = phonemeDict;

  const refPath = ($("clone-ref-path")?.value || "").trim();
  if (state.cloneBlob) {
    if (includeCloneData) {
      payload._pendingCloneBlob = state.cloneBlob;
    } else {
      payload.ref_audio_base64 = "<BASE64_AUDIO_DATA>";
    }
    delete payload.voice;
    delete payload.character;
  } else if (refPath) {
    payload.ref_audio = refPath;
    delete payload.voice;
    delete payload.character;
  }

  for (const [elId, key] of [
    ["opt-steps", "steps"],
    ["opt-cfg", "cfg"],
    ["opt-sway", "sway"],
    ["opt-seed", "seed"],
  ]) {
    const val = $(elId).value.trim();
    if (val !== "") payload[key] = Number(val);
  }

  return payload;
}

async function setSpeechOutput(
  blob,
  { sampleRate, format, ttfaMs, elapsedMs, synthesisMs, ignored, requestId, textFull, voiceName, deliveryLabel }
) {
  revokeUrlPair("speechDownloadUrl", "speechPlaybackUrl");

  const downloadUrl = URL.createObjectURL(blob);
  const playableBlob = await createPlayableAudioBlob(blob, format, sampleRate);
  const playbackUrl = format === "wav" ? downloadUrl : URL.createObjectURL(playableBlob);

  state.speechDownloadUrl = downloadUrl;
  state.speechPlaybackUrl = playbackUrl;

  await transport?.load({
    playbackUrl,
    downloadUrl,
    downloadName: `vieneu-${sampleRate}hz.${format}`,
    format,
    blob,
  });
  setTransportLed("ok");

  const dataBytes = format === "wav" ? Math.max(0, blob.size - 44) : blob.size;
  const durationSec = dataBytes / (sampleRate * 2);
  const rtf = durationSec > 0 ? (elapsedMs / 1000) / durationSec : 0;

  $("metric-ttfa").textContent = ttfaMs !== null ? `${Math.round(ttfaMs)} ms` : `${Math.round(elapsedMs)} ms`;
  $("metric-total-ms").textContent =
    synthesisMs !== null && synthesisMs !== undefined
      ? `${Math.round(synthesisMs)} / ${Math.round(elapsedMs)} ms`
      : `${Math.round(elapsedMs)} ms`;
  $("metric-duration").textContent = `${durationSec.toFixed(2)} s`;
  $("metric-rtf").textContent = rtf ? rtf.toFixed(3) : "-";
  $("metric-sr").textContent = `${sampleRate} Hz`;
  $("metric-bytes").textContent = formatBytes(blob.size);

  const reqPill = $("speech-req-id");
  if (reqPill) {
    if (requestId) {
      reqPill.textContent = requestId;
      reqPill.hidden = false;
    } else {
      reqPill.hidden = true;
    }
  }

  const ignoredBadge = $("speech-ignored-badge");
  if (ignored) {
    ignoredBadge.textContent = `Bỏ qua trên ${state.health?.mode || "v3turbo"}: ${ignored}`;
    ignoredBadge.hidden = false;
  } else {
    ignoredBadge.hidden = true;
  }

  const histDownloadUrl = URL.createObjectURL(blob);
  const histPlaybackUrl = format === "wav" ? histDownloadUrl : URL.createObjectURL(playableBlob);

  state.history.unshift({
    id: Date.now(),
    blob,
    downloadUrl: histDownloadUrl,
    playbackUrl: histPlaybackUrl,
    format,
    sampleRate,
    durationSec,
    voiceName,
    deliveryLabel,
    textFull,
    textPreview: textFull.slice(0, 72),
  });
  if (state.history.length > 12) {
    const removed = state.history.pop();
    if (removed.downloadUrl) URL.revokeObjectURL(removed.downloadUrl);
    if (removed.playbackUrl && removed.playbackUrl !== removed.downloadUrl) {
      URL.revokeObjectURL(removed.playbackUrl);
    }
  }
  renderSpeechHistory();
}

function renderSpeechHistory() {
  const container = $("speech-history");
  if (!container) return;
  if (state.history.length === 0) {
    container.innerHTML = `<div class="empty-state">Chưa có bản thu nào trong phiên này. Nhấn Tổng hợp để bắt đầu.</div>`;
    return;
  }
  container.innerHTML = state.history
    .map(
      (item) => `
      <div class="history-item">
        <div class="history-meta">
          <div class="history-title">${escapeHtml(item.textPreview)}</div>
          <div class="section-sub mono">${escapeHtml(item.voiceName)} · ${escapeHtml(item.deliveryLabel)} · ${item.sampleRate} Hz · ${item.format.toUpperCase()} · ${item.durationSec.toFixed(2)}s</div>
        </div>
        <div class="row">
          <button type="button" class="btn btn-sm" data-play-history="${item.id}">Nghe</button>
          <button type="button" class="btn btn-sm" data-restore-history="${item.id}" title="Nạp lại văn bản và giọng này">Khôi phục</button>
          <a class="btn btn-sm" href="${item.downloadUrl}" download="vieneu-${item.id}.${item.format}">Tải</a>
        </div>
      </div>`
    )
    .join("");

  container.querySelectorAll("[data-play-history]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const item = state.history.find((h) => String(h.id) === btn.dataset.playHistory);
      if (!item) return;
      await stopActiveSynthesis();
      await transport?.load({
        playbackUrl: item.playbackUrl,
        downloadUrl: item.downloadUrl,
        downloadName: `vieneu-${item.id}.${item.format}`,
        format: item.format,
        blob: item.blob,
        autoplay: true,
      });
      setTransportLed("ok");
    });
  });

  container.querySelectorAll("[data-restore-history]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = state.history.find((h) => String(h.id) === btn.dataset.restoreHistory);
      if (!item) return;
      $("speech-text").value = item.textFull;
      updateTextCounters();
      if (state.voices.some((v) => v.name === item.voiceName)) {
        selectSpeechVoice(item.voiceName);
      }
      $("speech-text").focus();
      showToast("Đã khôi phục nội dung vào trình soạn.");
    });
  });
}

export async function stopActiveSynthesis() {
  clearStreamFinishWait();
  if (state.abortController) {
    state.abortController.abort();
    state.abortController = null;
  }
  if (state.activePlayer) {
    await state.activePlayer.stop();
    state.activePlayer = null;
  }
  $("speech-stop").disabled = true;
  const submitBtn = $("speech-submit");
  submitBtn.disabled = false;
  submitBtn.removeAttribute("aria-busy");
  $("speech-status").textContent = "Đã dừng";
  setTransportLed("idle");
}

export async function runSpeechSynthesis() {
  let payload;
  try {
    payload = buildSpeechPayload({ includeCloneData: true });
  } catch (err) {
    showToast(err.message, "error");
    return;
  }

  await stopActiveSynthesis();
  const controller = new AbortController();
  state.abortController = controller;
  const submitBtn = $("speech-submit");
  submitBtn.disabled = true;
  submitBtn.setAttribute("aria-busy", "true");
  $("speech-stop").disabled = false;
  $("speech-status").textContent = "Đang chuẩn bị...";
  setTransportLed("active");

  try {
    if (payload._pendingCloneBlob) {
      payload.ref_audio_base64 = await blobToBase64(payload._pendingCloneBlob);
      delete payload._pendingCloneBlob;
    }

    const fmt = (payload.response_format || payload.format || "wav").toLowerCase();
    const voiceLabel = state.cloneBlob
      ? `Clone (${state.cloneName})`
      : payload.ref_audio
      ? `Ref (${payload.ref_audio})`
      : state.selectedVoice || "Mặc định";
    const textFull = payload.input || payload.text;

    if (state.delivery === "sync") {
      $("speech-status").textContent = "Đang tổng hợp...";
      const res = await api.speechSync(state.endpoint, payload, controller.signal);
      await setSpeechOutput(res.blob, {
        sampleRate: res.sampleRate,
        format: fmt,
        ttfaMs: res.elapsedMs,
        elapsedMs: res.elapsedMs,
        synthesisMs: res.synthesisMs,
        ignored: res.ignored,
        requestId: res.requestId,
        textFull,
        voiceName: voiceLabel,
        deliveryLabel: "Sync",
      });
      $("speech-status").textContent = "Hoàn tất";
      $("speech-audio").play().catch(() => {});
    } else {
      $("speech-status").textContent = "Đang chờ chunk đầu tiên...";
      transport?.setPlayable(false);
      const player = new RealtimePcmPlayer(payload.sample_rate, transport?.visualizer || null);
      state.activePlayer = player;
      await player.resume().catch(() => {});

      const onData = (pcmChunk, ttfaMs) => {
        player.pushPcmChunk(pcmChunk);
        $("metric-ttfa").textContent = `${Math.round(ttfaMs)} ms`;
        $("metric-duration").textContent = `${player.durationSec().toFixed(2)} s`;
        $("speech-status").textContent = "Đang phát streaming...";
      };

      const res =
        state.delivery === "sse"
          ? await api.speechStreamSSE(payload, {
              signal: controller.signal,
              onDelta: onData,
              onMeta: ({ sampleRate }) => {
                $("metric-sr").textContent = `${sampleRate} Hz`;
              },
            })
          : await api.speechStreamAudio(state.endpoint, payload, {
              signal: controller.signal,
              onChunk: onData,
              onMeta: ({ sampleRate }) => {
                $("metric-sr").textContent = `${sampleRate} Hz`;
              },
            });

      const finalBlob = fmt === "wav" ? player.toWavBlob() : player.toRawPcmBlob();
      const waitMs = Math.max(120, player.remainingMs() + 120);
      const finishedNormally = await new Promise((resolve) => {
        streamFinishResolve = resolve;
        streamFinishTimer = setTimeout(() => {
          streamFinishTimer = null;
          streamFinishResolve = null;
          resolve(true);
        }, waitMs);
      });

      if (!finishedNormally || state.activePlayer !== player) {
        return;
      }

      await player.stop();
      state.activePlayer = null;

      await setSpeechOutput(finalBlob, {
        sampleRate: res.sampleRate,
        format: fmt,
        ttfaMs: res.ttfaMs,
        elapsedMs: res.elapsedMs,
        synthesisMs: res.synthesisMs,
        ignored: res.ignored,
        requestId: res.requestId,
        textFull,
        voiceName: voiceLabel,
        deliveryLabel: state.delivery === "sse" ? "SSE" : "Stream",
      });
      $("speech-status").textContent = "Hoàn tất streaming";
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      $("speech-status").textContent = `Lỗi: ${err.message}`;
      setTransportLed("err");
      showToast(err.message, "error");
    }
  } finally {
    state.abortController = null;
    submitBtn.disabled = false;
    submitBtn.removeAttribute("aria-busy");
    $("speech-stop").disabled = true;
  }
}

export function onSpeechServerUpdate() {
  if (state.models?.sample_rates) {
    populateSampleRateSelect(
      $("opt-sample-rate"),
      state.models.sample_rates,
      state.health?.sample_rate || 48000
    );
  }
  if (typeof state.health?.apply_watermark === "boolean") {
    serverWatermarkDefault = state.health.apply_watermark;
    $("opt-watermark").checked = serverWatermarkDefault;
  }
  const mode = state.health?.mode || "v3turbo";
  const modeNote = $("v3nano-mode-note");
  const nanoDetails = $("v3nano-details");
  const nanoPill = $("v3nano-mode-pill");
  if (modeNote) {
    modeNote.hidden = mode !== "v3turbo";
  }
  if (nanoDetails) {
    nanoDetails.open = mode === "v3nano";
  }
  if (nanoPill) {
    nanoPill.textContent = mode === "v3nano" ? "Đang dùng (v3nano)" : "Thu gọn (v3turbo)";
  }
  updateSpeechSpecPill();
  renderEmotionTags();
  renderSpeechVoices();
  syncAdvancedOverrideBadge();
}

export function initSpeechStudio() {
  uiHooks.selectSpeechVoice = selectSpeechVoice;
  uiHooks.setSpeechCloneClip = setSpeechCloneClip;
  uiHooks.getSpeechSamplingOptions = getSpeechSamplingOptions;

  transport = new AudioTransportController({
    audioEl: $("speech-audio"),
    playBtn: $("transport-play-btn"),
    playIcon: $("transport-play-icon"),
    waveformWrap: $("waveform-wrap"),
    canvas: $("waveform-canvas"),
    timeEl: $("transport-time"),
    rateBtn: $("transport-rate-btn"),
    downloadLink: $("speech-download"),
    pcmNoteEl: $("speech-pcm-note"),
    onBeforePlay: async () => {
      if (state.activePlayer) {
        await stopActiveSynthesis();
      }
    },
  });
  uiHooks.themeListeners.push(() => transport?.visualizer?.redraw());

  const textArea = $("speech-text");
  textArea.addEventListener("input", updateTextCounters);
  textArea.addEventListener("keydown", (ev) => {
    if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
      ev.preventDefault();
      runSpeechSynthesis();
    }
  });

  $("emotion-tag-bar").addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-tag]");
    if (!btn) return;
    insertAtCursor(textArea, btn.dataset.tag);
  });

  $("speech-sample-btn").addEventListener("click", () => {
    textArea.value =
      "Xin chào các bạn! [cười] Đây là giọng đọc VieNeu-TTS v3 Turbo ở chất lượng 48 kHz với English code-switching.\n\nHôm nay trời mát mẻ quá [thở dài], cùng thử tính năng tổng hợp giọng nói ngay nhé!";
    updateTextCounters();
    textArea.focus();
  });

  $("speech-clear-btn").addEventListener("click", () => {
    textArea.value = "";
    updateTextCounters();
    textArea.focus();
  });

  $("voice-search").addEventListener("input", renderSpeechVoices);
  $("speech-voice").addEventListener("change", (ev) => {
    selectSpeechVoice(ev.target.value);
  });

  $("voice-filter-bar").addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-filter]");
    if (!btn) return;
    state.voiceFilter = btn.dataset.filter;
    for (const el of $("voice-filter-bar").querySelectorAll("[data-filter]")) {
      el.setAttribute("aria-pressed", String(el === btn));
    }
    renderSpeechVoices();
  });

  $("voice-gender-bar").addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-gender]");
    if (!btn) return;
    state.voiceGenderFilter = btn.dataset.gender;
    for (const el of $("voice-gender-bar").querySelectorAll("[data-gender]")) {
      el.setAttribute("aria-pressed", String(el === btn));
    }
    renderSpeechVoices();
  });

  const setDeliveryMode = (mode) => {
    state.delivery = mode;
    document.querySelectorAll("[data-delivery]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.delivery === mode));
    });
  };

  const openSpeechInspector = () => {
    try {
      const payload = buildSpeechPayload({ includeCloneData: false });
      uiHooks.openApiInspector?.({
        title: `Speech API (${state.endpoint})`,
        endpoint: state.endpoint,
        payload,
      });
    } catch (err) {
      showToast(err.message, "error");
    }
  };
  uiHooks.inspectHandlers.speech = openSpeechInspector;

  const pickerToggle = $("voice-picker-toggle");
  const pickerPanel = $("voice-picker-panel");
  const cloneToggle = $("clone-panel-toggle");
  const clonePanel = $("clone-panel");

  const toggleSubpanel = (target) => {
    const isPicker = target === "picker";
    const activePanel = isPicker ? pickerPanel : clonePanel;
    const otherPanel = isPicker ? clonePanel : pickerPanel;
    const activeBtn = isPicker ? pickerToggle : cloneToggle;
    const otherBtn = isPicker ? cloneToggle : pickerToggle;
    if (!activePanel) return;

    const nextOpen = activePanel.hidden;
    activePanel.hidden = !nextOpen;
    activeBtn?.setAttribute("aria-expanded", String(nextOpen));
    if (nextOpen) {
      if (otherPanel) otherPanel.hidden = true;
      otherBtn?.setAttribute("aria-expanded", "false");
      if (isPicker) {
        $("voice-list")?.querySelector('.voice-item[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
      }
    }
  };

  pickerToggle?.addEventListener("click", () => toggleSubpanel("picker"));
  cloneToggle?.addEventListener("click", () => toggleSubpanel("clone"));

  $("active-voice-preview-btn")?.addEventListener("click", (ev) => {
    if (state.selectedVoice) {
      previewVoice(state.selectedVoice, ev.currentTarget);
    }
  });

  $("opt-sample-rate")?.addEventListener("change", updateSpeechSpecPill);
  $("opt-format")?.addEventListener("change", updateSpeechSpecPill);

  document.querySelectorAll("[data-endpoint]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.endpoint = btn.dataset.endpoint;
      document.querySelectorAll("[data-endpoint]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      const sseBtn = document.querySelector('[data-delivery="sse"]');
      if (state.endpoint === "/tts") {
        sseBtn.disabled = true;
        if (state.delivery === "sse") setDeliveryMode("stream");
        if ($("opt-format").value === "wav") $("opt-format").value = "pcm";
      } else {
        sseBtn.disabled = false;
      }
      updateSpeechSpecPill();
    });
  });

  document.querySelectorAll("[data-delivery]").forEach((btn) => {
    btn.addEventListener("click", () => setDeliveryMode(btn.dataset.delivery));
  });

  bindDropzone($("clone-dropzone"), $("clone-file"), (file) => {
    setSpeechCloneClip(file, `${file.name} (${formatBytes(file.size)})`);
  });

  $("clone-file").addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) setSpeechCloneClip(file, `${file.name} (${formatBytes(file.size)})`);
  });

  $("clone-clear-btn").addEventListener("click", clearSpeechCloneClip);
  $("clone-to-enroll-btn").addEventListener("click", () => {
    if (!state.cloneBlob) return;
    uiHooks.preloadEnrollClip?.(state.cloneBlob, state.cloneName || "instant-clone.wav");
    uiHooks.switchTab?.("voices");
    $("enroll-name")?.focus();
  });

  bindMicButton($("clone-record-btn"), {
    onRecorded: (wavBlob) => {
      setSpeechCloneClip(wavBlob, `mic-clip.wav (${formatBytes(wavBlob.size)})`);
    },
  });

  // Advanced sliders & presets
  bindRangePair("opt-temperature-range", "opt-temperature");
  bindRangePair("opt-top-p-range", "opt-top-p");
  bindRangePair("opt-rep-penalty-range", "opt-rep-penalty");

  for (const id of [
    "opt-top-k",
    "opt-rep-window",
    "opt-max-chars",
    "opt-watermark",
    "opt-phoneme-json",
    "opt-speed",
    "opt-steps",
    "opt-cfg",
    "opt-sway",
    "opt-seed",
  ]) {
    $(id)?.addEventListener("input", syncAdvancedOverrideBadge);
    $(id)?.addEventListener("change", syncAdvancedOverrideBadge);
  }

  $("preset-balanced")?.addEventListener("click", () => applySamplingPreset("balanced"));
  $("preset-news")?.addEventListener("click", () => applySamplingPreset("news"));
  $("preset-story")?.addEventListener("click", () => applySamplingPreset("story"));
  $("preset-reset")?.addEventListener("click", () => applySamplingPreset("balanced"));

  $("speech-submit").addEventListener("click", runSpeechSynthesis);
  $("speech-stop").addEventListener("click", stopActiveSynthesis);
  $("speech-inspect-btn").addEventListener("click", openSpeechInspector);

  updateSpeechSpecPill();
  updateVoiceMeta();

  $("history-clear-btn").addEventListener("click", () => {
    const curSrc = $("speech-audio")?.src || "";
    const playingFromHistory = state.history.some((item) => item.playbackUrl === curSrc);
    if (playingFromHistory) {
      transport?.reset();
      setTransportLed("idle");
      $("speech-status").textContent = "Sẵn sàng tổng hợp";
    }
    for (const item of state.history) {
      if (item.downloadUrl) URL.revokeObjectURL(item.downloadUrl);
      if (item.playbackUrl && item.playbackUrl !== item.downloadUrl) {
        URL.revokeObjectURL(item.playbackUrl);
      }
    }
    state.history = [];
    renderSpeechHistory();
  });

  renderEmotionTags();
  syncAdvancedOverrideBadge();
}
