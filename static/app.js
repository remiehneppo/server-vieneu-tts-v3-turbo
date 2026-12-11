import * as api from "./api.js";
import {
  MicRecorder,
  RealtimePcmPlayer,
  WaveformVisualizer,
  blobToBase64,
} from "./audio.js";

const state = {
  voices: [],
  health: null,
  models: null,
  phonemeDict: {},
  endpoint: "/v1/audio/speech",
  delivery: "sync",
  voiceFilter: "all",
  libraryFilter: "all",
  cloneBlob: null,
  cloneName: "",
  clonePreviewUrl: null,
  enrollBlob: null,
  denoiseBlob: null,
  abortController: null,
  activePlayer: null,
  speechObjectUrl: null,
  convObjectUrl: null,
  denoiseOrigUrl: null,
  denoiseCleanUrl: null,
  batchObjectUrls: [],
  history: [],
  turns: [],
};

const $ = (id) => document.getElementById(id);

function showToast(message, variant = "info") {
  const region = $("toast-region");
  const el = document.createElement("div");
  el.className = "toast" + (variant === "error" ? " toast-err" : variant === "warn" ? " toast-warn" : "");
  el.textContent = message;
  region.appendChild(el);
  setTimeout(() => {
    el.remove();
  }, 4200);
}

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return "-";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/* -------------------------------------------------------------------------- */
/* Theme & API Key                                                            */
/* -------------------------------------------------------------------------- */

function initTheme() {
  const saved = localStorage.getItem("vieneu_theme") || "light";
  applyTheme(saved);
  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    localStorage.setItem("vieneu_theme", next);
  });
}

function applyTheme(theme) {
  if (theme === "dark") {
    document.documentElement.dataset.theme = "dark";
    $("theme-toggle").textContent = "Giao diện: Tối";
  } else {
    delete document.documentElement.dataset.theme;
    $("theme-toggle").textContent = "Giao diện: Sáng";
  }
  visualizer?.drawIdle();
}

function initApiKeyPopover() {
  const toggle = $("apikey-toggle");
  const popover = $("apikey-popover");
  const input = $("apikey-input");
  input.value = api.getApiKey();

  const updateLabel = () => {
    toggle.textContent = api.getApiKey() ? "API Key (Đã đặt)" : "API Key";
  };
  updateLabel();

  toggle.addEventListener("click", () => {
    const open = popover.hidden;
    popover.hidden = !open;
    toggle.setAttribute("aria-expanded", String(open));
    if (open) input.focus();
  });

  $("apikey-save").addEventListener("click", () => {
    api.setApiKey(input.value.trim());
    updateLabel();
    popover.hidden = true;
    toggle.setAttribute("aria-expanded", "false");
    showToast("Đã lưu API Key cho phiên hiện tại.");
    refreshServerState();
  });

  $("apikey-clear").addEventListener("click", () => {
    input.value = "";
    api.setApiKey("");
    updateLabel();
    popover.hidden = true;
    toggle.setAttribute("aria-expanded", "false");
    showToast("Đã xóa API Key.");
  });
}

/* -------------------------------------------------------------------------- */
/* Tabs with Keyboard Support (WCAG 2.2 AA)                                   */
/* -------------------------------------------------------------------------- */

function initTabs() {
  const tabs = Array.from(document.querySelectorAll('.tabbar [role="tab"]'));
  const activate = (tab) => {
    const target = tab.dataset.tab;
    for (const t of tabs) {
      const active = t === tab;
      t.setAttribute("aria-selected", String(active));
      t.tabIndex = active ? 0 : -1;
      $(`panel-${t.dataset.tab}`).hidden = !active;
    }
    if (target === "system") {
      renderSystemSpecs();
    }
  };

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => activate(tab));
    tab.addEventListener("keydown", (ev) => {
      let nextIdx = null;
      if (ev.key === "ArrowRight") nextIdx = (index + 1) % tabs.length;
      else if (ev.key === "ArrowLeft") nextIdx = (index - 1 + tabs.length) % tabs.length;
      else if (ev.key === "Home") nextIdx = 0;
      else if (ev.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx !== null) {
        ev.preventDefault();
        tabs[nextIdx].focus();
        activate(tabs[nextIdx]);
      }
    });
  });
}

/* -------------------------------------------------------------------------- */
/* Server State Loading                                                       */
/* -------------------------------------------------------------------------- */

async function refreshServerState() {
  const pill = $("health-pill");
  const healthText = $("health-text");
  try {
    const [health, voicesRes, modelsRes] = await Promise.all([
      api.getHealth(),
      api.getVoices(),
      api.getModels(),
    ]);
    state.health = health;
    state.voices = voicesRes.data || [];
    state.models = modelsRes.data?.[0] || null;

    pill.className = "pill pill-ok";
    healthText.textContent = `Online · ${health.device} (${health.backend}) · ${health.sample_rate} Hz`;
    $("model-badge").textContent = `${health.mode || "v3turbo"} · ${health.native_sample_rate || health.sample_rate} Hz`;

    renderSpeechVoiceSelect();
    renderBatchVoiceSelect();
    renderVoicesLibrary();
    renderConversationTurns();
    renderSystemSpecs();

    try {
      const dictRes = await api.getPhonemeDict();
      state.phonemeDict = dictRes.entries || {};
      renderPhonemeDictTable();
    } catch {
      // May require API key when auth is enabled
    }
  } catch (err) {
    pill.className = "pill pill-err";
    healthText.textContent = `Lỗi kết nối: ${err.message}`;
  }
}

/* -------------------------------------------------------------------------- */
/* Tab 1: Speech Studio                                                       */
/* -------------------------------------------------------------------------- */

let visualizer = null;

function insertAtCursor(el, token) {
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

function bindMicRecorderButton(btn, onRecorded) {
  let recorder = null;
  btn.addEventListener("click", async () => {
    if (!recorder) {
      try {
        recorder = new MicRecorder();
        await recorder.start();
        btn.textContent = "Dừng ghi âm";
        btn.classList.add("btn-danger");
      } catch (err) {
        recorder = null;
        showToast(`Không mở được micro: ${err.message}`, "error");
      }
    } else {
      const wavBlob = await recorder.stop();
      recorder = null;
      btn.textContent = "Ghi âm micro";
      btn.classList.remove("btn-danger");
      onRecorded(wavBlob);
    }
  });
}

function filteredSpeechVoices() {
  const query = $("voice-search").value.trim().toLowerCase();
  return state.voices.filter((v) => {
    if (state.voiceFilter === "custom" && v.source !== "custom") return false;
    if (["north", "central", "south"].includes(state.voiceFilter) && v.region !== state.voiceFilter) return false;
    if (!query) return true;
    const hay = `${v.name} ${v.label || ""} ${v.region || ""} ${v.description || ""}`.toLowerCase();
    return hay.includes(query);
  });
}

function renderSpeechVoiceSelect() {
  const select = $("speech-voice");
  const previous = select.value;
  const list = filteredSpeechVoices();
  select.innerHTML = "";

  if (list.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "Không có giọng khớp bộ lọc";
    select.appendChild(opt);
    $("speech-voice-meta").textContent = "";
  } else {
    for (const v of list) {
      const opt = document.createElement("option");
      opt.value = v.name;
      const prefix = v.source === "custom" ? "[Custom] " : "";
      opt.textContent = `${prefix}${v.label || v.name}`;
      select.appendChild(opt);
    }
    const defaultMatch = list.find((v) => v.name === previous) || list.find((v) => v.name === "Thục Đoan") || list[0];
    select.value = defaultMatch.name;
    updateVoiceMeta();
  }
  $("voice-count-badge").textContent = `${list.length}/${state.voices.length} giọng`;
}

function updateVoiceMeta() {
  const selected = state.voices.find((v) => v.name === $("speech-voice").value);
  if (!selected) {
    $("speech-voice-meta").textContent = "";
    return;
  }
  const regionMap = { north: "Miền Bắc", central: "Miền Trung", south: "Miền Nam" };
  const genderMap = { male: "Nam", female: "Nữ" };
  const parts = [
    selected.source === "custom" ? "Custom Clone" : "Preset",
    regionMap[selected.region] || selected.region,
    genderMap[selected.gender] || selected.gender,
    selected.description || "",
  ].filter(Boolean);
  $("speech-voice-meta").textContent = parts.join(" · ");
}

function initSpeechStudio() {
  visualizer = new WaveformVisualizer($("waveform-canvas"));

  const textArea = $("speech-text");
  textArea.addEventListener("input", () => {
    $("speech-char-count").textContent = `${textArea.value.length} ký tự`;
  });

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
    $("speech-char-count").textContent = `${textArea.value.length} ký tự`;
  });

  $("voice-search").addEventListener("input", renderSpeechVoiceSelect);
  $("speech-voice").addEventListener("change", updateVoiceMeta);

  $("voice-filter-bar").addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-filter]");
    if (!btn) return;
    state.voiceFilter = btn.dataset.filter;
    for (const el of $("voice-filter-bar").querySelectorAll("[data-filter]")) {
      el.setAttribute("aria-pressed", String(el === btn));
    }
    renderSpeechVoiceSelect();
  });

  document.querySelectorAll("[data-endpoint]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.endpoint = btn.dataset.endpoint;
      document.querySelectorAll("[data-endpoint]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      const sseBtn = document.querySelector('[data-delivery="sse"]');
      if (state.endpoint === "/tts") {
        sseBtn.disabled = true;
        if (state.delivery === "sse") {
          setDeliveryMode("stream");
        }
      } else {
        sseBtn.disabled = false;
      }
    });
  });

  const setDeliveryMode = (mode) => {
    state.delivery = mode;
    document.querySelectorAll("[data-delivery]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.delivery === mode));
    });
  };
  document.querySelectorAll("[data-delivery]").forEach((btn) => {
    btn.addEventListener("click", () => setDeliveryMode(btn.dataset.delivery));
  });

  // Quick clone clip & mic recorder
  const setCloneClip = (blob, name) => {
    if (state.clonePreviewUrl) {
      URL.revokeObjectURL(state.clonePreviewUrl);
    }
    state.clonePreviewUrl = URL.createObjectURL(blob);
    state.cloneBlob = blob;
    state.cloneName = name;
    $("clone-clip-name").textContent = name;
    $("clone-clear-btn").disabled = false;
    $("clone-active-pill").hidden = false;
    const preview = $("clone-preview");
    preview.src = state.clonePreviewUrl;
    preview.hidden = false;
  };

  $("clone-file").addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) setCloneClip(file, `${file.name} (${formatBytes(file.size)})`);
  });

  $("clone-clear-btn").addEventListener("click", () => {
    if (state.clonePreviewUrl) {
      URL.revokeObjectURL(state.clonePreviewUrl);
      state.clonePreviewUrl = null;
    }
    state.cloneBlob = null;
    state.cloneName = "";
    $("clone-file").value = "";
    $("clone-clip-name").textContent = "Chưa chọn clip mẫu";
    $("clone-clear-btn").disabled = true;
    $("clone-active-pill").hidden = true;
    const preview = $("clone-preview");
    preview.removeAttribute("src");
    preview.hidden = true;
  });

  bindMicRecorderButton($("clone-record-btn"), (wavBlob) => {
    setCloneClip(wavBlob, `mic-clip.wav (${formatBytes(wavBlob.size)})`);
  });

  $("speech-submit").addEventListener("click", runSpeechSynthesis);
  $("speech-stop").addEventListener("click", stopActiveSynthesis);
  $("history-clear-btn").addEventListener("click", () => {
    for (const item of state.history) {
      URL.revokeObjectURL(item.url);
    }
    state.history = [];
    renderSpeechHistory();
  });
}

async function stopActiveSynthesis() {
  if (state.abortController) {
    state.abortController.abort();
    state.abortController = null;
  }
  if (state.activePlayer) {
    await state.activePlayer.stop();
    state.activePlayer = null;
  }
  $("speech-stop").disabled = true;
  $("speech-submit").disabled = false;
  $("speech-status").textContent = "Đã dừng";
}

function buildSpeechPayload() {
  const text = $("speech-text").value.trim();
  if (!text) {
    throw new Error("Vui lòng nhập văn bản cần đọc.");
  }

  let phonemeDict = null;
  const rawDict = $("opt-phoneme-json").value.trim();
  if (rawDict) {
    try {
      const parsed = JSON.parse(rawDict);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        phonemeDict = parsed;
      } else {
        throw new Error("JSON phải là object.");
      }
    } catch (err) {
      throw new Error(`Phoneme dict JSON không hợp lệ: ${err.message}`);
    }
  }

  const fmt = $("opt-format").value;
  const sampleRate = Number($("opt-sample-rate").value);
  const speed = Number($("opt-speed").value || 1.0);
  const isOpenAI = state.endpoint === "/v1/audio/speech";

  const payload = isOpenAI
    ? {
        model: "vieneu-v3-turbo",
        input: text,
        voice: $("speech-voice").value || undefined,
        response_format: fmt,
        speed,
        stream: state.delivery !== "sync",
        stream_format: state.delivery === "sse" ? "sse" : "audio",
      }
    : {
        text,
        character: $("speech-voice").value || undefined,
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

  const optionalNums = [
    ["opt-steps", "steps"],
    ["opt-cfg", "cfg"],
    ["opt-sway", "sway"],
    ["opt-seed", "seed"],
  ];
  for (const [elId, key] of optionalNums) {
    const val = $(elId).value.trim();
    if (val !== "") payload[key] = Number(val);
  }

  return payload;
}

function setSpeechOutput(blob, { sampleRate, format, ttfaMs, elapsedMs, ignored, textPreview, voiceName }) {
  if (state.speechObjectUrl) {
    URL.revokeObjectURL(state.speechObjectUrl);
  }
  const url = URL.createObjectURL(blob);
  state.speechObjectUrl = url;

  const audioEl = $("speech-audio");
  if (format === "wav") {
    audioEl.src = url;
  } else {
    audioEl.removeAttribute("src");
  }

  const dl = $("speech-download");
  dl.href = url;
  dl.download = `vieneu-${sampleRate}hz.${format}`;
  dl.setAttribute("aria-disabled", "false");

  const dataBytes = format === "wav" ? Math.max(0, blob.size - 44) : blob.size;
  const durationSec = dataBytes / (sampleRate * 2);
  const rtf = durationSec > 0 ? (elapsedMs / 1000) / durationSec : 0;

  $("metric-ttfa").textContent = ttfaMs !== null ? `${Math.round(ttfaMs)} ms` : `${Math.round(elapsedMs)} ms`;
  $("metric-total-ms").textContent = `${Math.round(elapsedMs)} ms`;
  $("metric-duration").textContent = `${durationSec.toFixed(2)} s`;
  $("metric-rtf").textContent = rtf ? rtf.toFixed(3) : "-";
  $("metric-sr").textContent = `${sampleRate} Hz`;
  $("metric-bytes").textContent = formatBytes(blob.size);

  const ignoredBadge = $("speech-ignored-badge");
  if (ignored) {
    ignoredBadge.textContent = `Bỏ qua trên v3turbo: ${ignored}`;
    ignoredBadge.hidden = false;
  } else {
    ignoredBadge.hidden = true;
  }

  state.history.unshift({
    id: Date.now(),
    url: URL.createObjectURL(blob),
    format,
    sampleRate,
    durationSec,
    voiceName,
    textPreview,
  });
  if (state.history.length > 10) {
    const removed = state.history.pop();
    URL.revokeObjectURL(removed.url);
  }
  renderSpeechHistory();
}

function renderSpeechHistory() {
  const container = $("speech-history");
  if (state.history.length === 0) {
    container.innerHTML = `<div class="empty-state">Chưa có bản thu nào trong phiên này. Nhấn Tổng hợp để bắt đầu.</div>`;
    return;
  }
  container.innerHTML = state.history
    .map(
      (item) => `
      <div class="history-item">
        <div style="min-width: 0; flex: 1;">
          <div style="font-weight: 600; font-size: 13px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">${escapeHtml(item.textPreview)}</div>
          <div class="section-sub mono">${escapeHtml(item.voiceName)} · ${item.sampleRate} Hz · ${item.durationSec.toFixed(2)}s</div>
        </div>
        <div class="row">
          <button type="button" class="btn btn-sm" data-play-history="${item.id}">Nghe</button>
          <a class="btn btn-sm" href="${item.url}" download="vieneu-${item.id}.${item.format}">Tải</a>
        </div>
      </div>`
    )
    .join("");

  container.querySelectorAll("[data-play-history]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = state.history.find((h) => String(h.id) === btn.dataset.playHistory);
      if (item && item.format === "wav") {
        $("speech-audio").src = item.url;
        $("speech-audio").play().catch(() => {});
      } else {
        showToast("Bản thu PCM thô — dùng nút Tải để lưu file.", "warn");
      }
    });
  });
}

async function runSpeechSynthesis() {
  let payload;
  try {
    payload = buildSpeechPayload();
  } catch (err) {
    showToast(err.message, "error");
    return;
  }

  await stopActiveSynthesis();
  const controller = new AbortController();
  state.abortController = controller;
  $("speech-submit").disabled = true;
  $("speech-stop").disabled = false;
  $("speech-status").textContent = "Đang chuẩn bị...";

  try {
    if (state.cloneBlob) {
      payload.ref_audio_base64 = await blobToBase64(state.cloneBlob);
      delete payload.voice;
      delete payload.character;
    }

    const fmt = (payload.response_format || payload.format || "wav").toLowerCase();
    const voiceLabel = state.cloneBlob ? `Clone (${state.cloneName})` : ($("speech-voice").value || "Mặc định");
    const textPreview = (payload.input || payload.text).slice(0, 64);

    if (state.delivery === "sync") {
      $("speech-status").textContent = "Đang tổng hợp...";
      const res = await api.speechSync(state.endpoint, payload, controller.signal);
      setSpeechOutput(res.blob, {
        sampleRate: res.sampleRate,
        format: fmt,
        ttfaMs: res.elapsedMs,
        elapsedMs: res.elapsedMs,
        ignored: res.ignored,
        textPreview,
        voiceName: voiceLabel,
      });
      $("speech-status").textContent = "Hoàn tất";
      if (fmt === "wav") {
        $("speech-audio").play().catch(() => {});
      }
    } else {
      $("speech-status").textContent = "Đang chờ chunk đầu tiên...";
      const player = new RealtimePcmPlayer(payload.sample_rate, visualizer);
      state.activePlayer = player;
      await player.resume();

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
      setSpeechOutput(finalBlob, {
        sampleRate: res.sampleRate,
        format: fmt,
        ttfaMs: res.ttfaMs,
        elapsedMs: res.elapsedMs,
        ignored: res.ignored,
        textPreview,
        voiceName: voiceLabel,
      });
      $("speech-status").textContent = "Hoàn tất streaming";
      setTimeout(() => {
        if (state.activePlayer === player) {
          player.stop();
          state.activePlayer = null;
        }
      }, Math.max(400, player.durationSec() * 1000 + 300));
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      $("speech-status").textContent = `Lỗi: ${err.message}`;
      showToast(err.message, "error");
    }
  } finally {
    state.abortController = null;
    $("speech-submit").disabled = false;
    $("speech-stop").disabled = true;
  }
}

/* -------------------------------------------------------------------------- */
/* Tab 2: Conversation                                                        */
/* -------------------------------------------------------------------------- */

function initConversation() {
  state.turns = [
    { voice: "Thục Đoan", text: "Xin chào mọi người! [cười] Hôm nay chúng ta cùng thử tính năng hội thoại nhiều giọng.", pause_ms: 350 },
    { voice: "Minh Đức", text: "Nghe mượt mà và tự nhiên lắm! Giọng đọc có thể xen kẽ Bắc và Nam dễ dàng.", pause_ms: 350 },
  ];

  $("conv-add-btn").addEventListener("click", () => {
    const defaultVoice = state.voices[0]?.name || "Thục Đoan";
    state.turns.push({ voice: defaultVoice, text: "", pause_ms: Number($("conv-pause").value || 350) });
    renderConversationTurns();
  });

  $("conv-sample-btn").addEventListener("click", () => {
    state.turns = [
      { voice: "Thục Đoan", text: "Ủa, hôm nay sao thấy im ắng vậy ta? [thở dài]", pause_ms: 400 },
      { voice: "Minh Đức", text: "Đang tập trung chạy benchmark đó bạn ơi! [cười]", pause_ms: 350 },
      { voice: "Thục Đoan", text: "[hắng giọng] Vậy chúng ta bắt đầu phần thử nghiệm ngay nhé.", pause_ms: 300 },
    ];
    renderConversationTurns();
  });

  $("conv-submit-btn").addEventListener("click", runConversation);
}

function renderConversationTurns() {
  const container = $("conv-turns");
  if (!container) return;
  const voiceOptions = state.voices
    .map((v) => `<option value="${escapeHtml(v.name)}">${escapeHtml(v.label || v.name)}</option>`)
    .join("");

  container.innerHTML = state.turns
    .map(
      (turn, idx) => `
      <div class="turn-card" data-turn-index="${idx}">
        <div class="row-between">
          <span class="pill mono">Lượt #${idx + 1}</span>
          <div class="row">
            <label class="section-sub" for="turn-pause-${idx}">Nghỉ (ms):</label>
            <input id="turn-pause-${idx}" class="input mono" type="number" min="0" max="10000" step="50" value="${turn.pause_ms ?? 350}" data-turn-pause="${idx}" style="width: 90px;" />
            <button type="button" class="btn btn-sm" data-turn-up="${idx}" aria-label="Đưa lượt ${idx + 1} lên" ${idx === 0 ? "disabled" : ""}>↑</button>
            <button type="button" class="btn btn-sm" data-turn-down="${idx}" aria-label="Đưa lượt ${idx + 1} xuống" ${idx === state.turns.length - 1 ? "disabled" : ""}>↓</button>
            <button type="button" class="btn btn-sm" data-turn-remove="${idx}" ${state.turns.length <= 1 ? "disabled" : ""}>Xóa</button>
          </div>
        </div>
        <div class="row">
          <select class="select" data-turn-voice="${idx}" aria-label="Giọng cho lượt ${idx + 1}" style="flex: 0 1 280px;">${voiceOptions}</select>
          <input class="input" type="text" data-turn-text="${idx}" value="${escapeHtml(turn.text)}" placeholder="Nội dung lời thoại..." style="flex: 1 1 260px;" />
        </div>
        <div class="chip-bar">
          <button type="button" class="chip" data-turn-tag="[cười]" data-turn-idx="${idx}">[cười]</button>
          <button type="button" class="chip" data-turn-tag="[thở dài]" data-turn-idx="${idx}">[thở dài]</button>
          <button type="button" class="chip" data-turn-tag="[hắng giọng]" data-turn-idx="${idx}">[hắng giọng]</button>
        </div>
      </div>`
    )
    .join("");

  state.turns.forEach((turn, idx) => {
    const sel = container.querySelector(`[data-turn-voice="${idx}"]`);
    if (sel && state.voices.some((v) => v.name === turn.voice)) {
      sel.value = turn.voice;
    }
    sel?.addEventListener("change", (ev) => {
      state.turns[idx].voice = ev.target.value;
    });
    container.querySelector(`[data-turn-text="${idx}"]`)?.addEventListener("input", (ev) => {
      state.turns[idx].text = ev.target.value;
    });
    container.querySelector(`[data-turn-pause="${idx}"]`)?.addEventListener("input", (ev) => {
      state.turns[idx].pause_ms = Number(ev.target.value || 0);
    });
    container.querySelector(`[data-turn-up="${idx}"]`)?.addEventListener("click", () => {
      if (idx > 0) {
        [state.turns[idx - 1], state.turns[idx]] = [state.turns[idx], state.turns[idx - 1]];
        renderConversationTurns();
      }
    });
    container.querySelector(`[data-turn-down="${idx}"]`)?.addEventListener("click", () => {
      if (idx < state.turns.length - 1) {
        [state.turns[idx], state.turns[idx + 1]] = [state.turns[idx + 1], state.turns[idx]];
        renderConversationTurns();
      }
    });
    container.querySelector(`[data-turn-remove="${idx}"]`)?.addEventListener("click", () => {
      state.turns.splice(idx, 1);
      renderConversationTurns();
    });
    container.querySelectorAll(`[data-turn-idx="${idx}"]`).forEach((chip) => {
      chip.addEventListener("click", () => {
        const input = container.querySelector(`[data-turn-text="${idx}"]`);
        insertAtCursor(input, chip.dataset.turnTag);
        state.turns[idx].text = input.value;
      });
    });
  });
}

async function runConversation() {
  const turns = state.turns
    .map((t) => ({ voice: t.voice, text: t.text.trim(), pause_ms: Number(t.pause_ms ?? 350) }))
    .filter((t) => t.text.length > 0);
  if (turns.length === 0) {
    showToast("Cần ít nhất 1 lượt thoại có nội dung.", "error");
    return;
  }

  const btn = $("conv-submit-btn");
  btn.disabled = true;
  $("conv-metrics").textContent = "Đang tổng hợp...";
  try {
    const fmt = $("conv-format").value;
    const sampleRate = Number($("conv-sample-rate").value);
    const res = await api.speechConversation({
      turns,
      default_pause_ms: Number($("conv-pause").value || 350),
      sample_rate: sampleRate,
      response_format: fmt,
    });
    if (state.convObjectUrl) URL.revokeObjectURL(state.convObjectUrl);
    state.convObjectUrl = URL.createObjectURL(res.blob);

    if (fmt === "wav") {
      $("conv-audio").src = state.convObjectUrl;
      $("conv-audio").play().catch(() => {});
    }
    const dl = $("conv-download");
    dl.href = state.convObjectUrl;
    dl.download = `vieneu-conversation.${fmt}`;
    dl.setAttribute("aria-disabled", "false");
    $("conv-metrics").textContent = `${res.turnCount} lượt · ${res.sampleRate} Hz · ${Math.round(res.elapsedMs)} ms`;
  } catch (err) {
    $("conv-metrics").textContent = "Lỗi";
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
  }
}

/* -------------------------------------------------------------------------- */
/* Tab 3: Batch Synthesis                                                     */
/* -------------------------------------------------------------------------- */

function renderBatchVoiceSelect() {
  const select = $("batch-voice");
  if (!select) return;
  const prev = select.value;
  select.innerHTML = state.voices
    .map((v) => `<option value="${escapeHtml(v.name)}">${escapeHtml(v.label || v.name)}</option>`)
    .join("");
  if (prev && state.voices.some((v) => v.name === prev)) select.value = prev;
}

function initBatch() {
  const area = $("batch-texts");
  const updateCount = () => {
    const count = area.value.split("\n").map((s) => s.trim()).filter(Boolean).length;
    $("batch-line-count").textContent = `${count} câu`;
  };
  area.addEventListener("input", updateCount);
  $("batch-submit-btn").addEventListener("click", runBatch);
}

async function runBatch() {
  const inputs = $("batch-texts").value.split("\n").map((s) => s.trim()).filter(Boolean);
  if (inputs.length === 0) {
    showToast("Nhập ít nhất 1 dòng văn bản.", "error");
    return;
  }
  const btn = $("batch-submit-btn");
  btn.disabled = true;
  $("batch-summary").textContent = `Đang tổng hợp ${inputs.length} câu...`;
  try {
    const res = await api.speechBatch({
      inputs,
      voice: $("batch-voice").value || undefined,
      batch_size: Number($("batch-size").value || 16),
      sample_rate: Number($("batch-sample-rate").value || 48000),
      response_format: "wav",
    });
    const rtf = res.realtime_factor ? res.realtime_factor.toFixed(3) : "-";
    $("batch-summary").textContent = `${res.count} câu · tổng ${res.total_audio_duration_sec.toFixed(2)}s audio · xử lý ${Math.round(res.synthesis_ms)} ms · RTF ${rtf}`;

    for (const oldUrl of state.batchObjectUrls) {
      URL.revokeObjectURL(oldUrl);
    }
    state.batchObjectUrls = [];

    const itemUrls = res.items.map((item) => {
      const bin = atob(item.audio_base64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) {
        bytes[i] = bin.charCodeAt(i);
      }
      const url = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
      state.batchObjectUrls.push(url);
      return url;
    });

    $("batch-results").innerHTML = `
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>#</th>
              <th>Nội dung</th>
              <th>Thời lượng</th>
              <th>Nghe / Tải</th>
            </tr>
          </thead>
          <tbody>
            ${res.items
              .map(
                (item, i) => `
              <tr>
                <td class="mono">${item.index + 1}</td>
                <td>${escapeHtml(item.text)}</td>
                <td class="mono">${item.audio_duration_sec.toFixed(2)}s</td>
                <td>
                  <div class="row">
                    <audio class="batch-audio" controls src="${itemUrls[i]}"></audio>
                    <a class="btn btn-sm" href="${itemUrls[i]}" download="batch-${item.index + 1}.wav">Tải</a>
                  </div>
                </td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>`;
  } catch (err) {
    $("batch-summary").textContent = "Lỗi";
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
  }
}

/* -------------------------------------------------------------------------- */
/* Tab 4: Voices & Denoise                                                    */
/* -------------------------------------------------------------------------- */

function initVoicesAndDenoise() {
  $("enroll-file").addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) {
      state.enrollBlob = file;
      $("enroll-file-name").textContent = `${file.name} (${formatBytes(file.size)})`;
    }
  });

  bindMicRecorderButton($("enroll-record-btn"), (wavBlob) => {
    state.enrollBlob = wavBlob;
    $("enroll-file-name").textContent = `mic-enroll.wav (${formatBytes(wavBlob.size)})`;
  });

  $("enroll-submit-btn").addEventListener("click", async () => {
    const name = $("enroll-name").value.trim();
    if (!name) {
      showToast("Vui lòng nhập tên giọng mới.", "error");
      return;
    }
    if (!state.enrollBlob) {
      showToast("Cần chọn hoặc ghi âm clip mẫu 3-8 giây.", "error");
      return;
    }
    const btn = $("enroll-submit-btn");
    btn.disabled = true;
    try {
      await api.enrollVoice({
        name,
        description: $("enroll-desc").value.trim(),
        blob: state.enrollBlob,
        denoise: $("enroll-denoise").checked,
        persist: $("enroll-persist").checked,
      });
      showToast(`Đã đăng ký giọng "${name}" thành công.`);
      $("enroll-name").value = "";
      $("enroll-desc").value = "";
      await refreshServerState();
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
    }
  });

  $("denoise-file").addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) {
      state.denoiseBlob = file;
      $("denoise-file-name").textContent = `${file.name} (${formatBytes(file.size)})`;
      if (state.denoiseOrigUrl) URL.revokeObjectURL(state.denoiseOrigUrl);
      state.denoiseOrigUrl = URL.createObjectURL(file);
      $("denoise-orig-audio").src = state.denoiseOrigUrl;
    }
  });

  $("denoise-submit-btn").addEventListener("click", async () => {
    if (!state.denoiseBlob) {
      showToast("Vui lòng chọn file audio cần lọc nhiễu.", "error");
      return;
    }
    const btn = $("denoise-submit-btn");
    btn.disabled = true;
    try {
      const res = await api.denoiseAudio({ blob: state.denoiseBlob });
      if (state.denoiseCleanUrl) URL.revokeObjectURL(state.denoiseCleanUrl);
      state.denoiseCleanUrl = URL.createObjectURL(res.blob);
      $("denoise-clean-audio").src = state.denoiseCleanUrl;
      const dl = $("denoise-download");
      dl.href = state.denoiseCleanUrl;
      dl.setAttribute("aria-disabled", "false");
      showToast(`Đã lọc nhiễu (${res.sampleRate} Hz).`);
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
    }
  });

  $("library-search").addEventListener("input", renderVoicesLibrary);
  $("library-filter-bar").addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-lib-filter]");
    if (!btn) return;
    state.libraryFilter = btn.dataset.libFilter;
    for (const el of $("library-filter-bar").querySelectorAll("[data-lib-filter]")) {
      el.setAttribute("aria-pressed", String(el === btn));
    }
    renderVoicesLibrary();
  });
}

function renderVoicesLibrary() {
  const tbody = $("voices-table-body");
  if (!tbody) return;
  const query = $("library-search").value.trim().toLowerCase();
  const rows = state.voices.filter((v) => {
    const src = v.source || "preset";
    if (state.libraryFilter !== "all" && src !== state.libraryFilter) return false;
    if (!query) return true;
    return `${v.name} ${v.label || ""} ${v.region || ""} ${v.description || ""}`.toLowerCase().includes(query);
  });

  if (rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted" style="text-align: center;">Không có giọng nào khớp điều kiện lọc.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map((v) => {
      const isCustom = v.source === "custom";
      const badge = isCustom
        ? `<span class="pill pill-accent">Custom</span>`
        : `<span class="pill">Preset</span>`;
      const action = isCustom
        ? `<button type="button" class="btn btn-sm btn-danger" data-delete-voice="${escapeHtml(v.name)}">Xóa</button>`
        : `<button type="button" class="btn btn-sm" data-use-voice="${escapeHtml(v.name)}">Dùng</button>`;
      return `
        <tr>
          <td style="font-weight: 600;">${escapeHtml(v.name)}</td>
          <td>${escapeHtml(v.label || v.description || "-")}</td>
          <td class="mono">${escapeHtml(v.region || "-")} / ${escapeHtml(v.gender || "-")}</td>
          <td>${badge}</td>
          <td>${action}</td>
        </tr>`;
    })
    .join("");

  tbody.querySelectorAll("[data-delete-voice]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const name = btn.dataset.deleteVoice;
      try {
        await api.deleteVoice(name);
        showToast(`Đã xóa giọng "${name}".`);
        await refreshServerState();
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  });

  tbody.querySelectorAll("[data-use-voice]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("speech-voice").value = btn.dataset.useVoice;
      updateVoiceMeta();
      $("tab-speech").click();
    });
  });
}

/* -------------------------------------------------------------------------- */
/* Tab 5: Phoneme Dict & System                                               */
/* -------------------------------------------------------------------------- */

function initSystemPanel() {
  $("dict-add-btn").addEventListener("click", () => {
    const word = $("dict-word").value.trim();
    const ipa = $("dict-ipa").value.trim();
    if (!word || !ipa) {
      showToast("Cần nhập đủ từ gốc và phiên âm IPA.", "error");
      return;
    }
    state.phonemeDict[word] = ipa;
    $("dict-word").value = "";
    $("dict-ipa").value = "";
    renderPhonemeDictTable();
  });

  $("dict-reload-btn").addEventListener("click", async () => {
    try {
      const res = await api.getPhonemeDict();
      state.phonemeDict = res.entries || {};
      renderPhonemeDictTable();
      showToast("Đã tải lại từ điển phát âm.");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("dict-save-btn").addEventListener("click", async () => {
    try {
      const res = await api.putPhonemeDict(state.phonemeDict, true);
      state.phonemeDict = res.entries || {};
      renderPhonemeDictTable();
      showToast(`Đã lưu ${res.count} mục vào server.`);
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("bench-run-btn").addEventListener("click", runSystemBenchmark);
}

function renderPhonemeDictTable() {
  const tbody = $("dict-table-body");
  if (!tbody) return;
  const entries = Object.entries(state.phonemeDict);
  if (entries.length === 0) {
    tbody.innerHTML = `<tr><td colspan="3" class="muted" style="text-align: center;">Chưa có mục từ điển phát âm nào.</td></tr>`;
    return;
  }
  tbody.innerHTML = entries
    .map(
      ([word, ipa]) => `
      <tr>
        <td style="font-weight: 600;">${escapeHtml(word)}</td>
        <td>
          <input class="input mono" type="text" value="${escapeHtml(ipa)}" data-edit-dict="${escapeHtml(word)}" aria-label="IPA cho ${escapeHtml(word)}" />
        </td>
        <td>
          <div class="row">
            <button type="button" class="btn btn-sm" data-test-dict="${escapeHtml(word)}">Nghe thử</button>
            <button type="button" class="btn btn-sm btn-danger" data-del-dict="${escapeHtml(word)}">Xóa</button>
          </div>
        </td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll("[data-edit-dict]").forEach((input) => {
    input.addEventListener("input", () => {
      state.phonemeDict[input.dataset.editDict] = input.value;
    });
  });

  tbody.querySelectorAll("[data-test-dict]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const word = btn.dataset.testDict;
      const ipa = (state.phonemeDict[word] || "").trim();
      if (!ipa) {
        showToast("Phiên âm IPA không được rỗng.", "error");
        return;
      }
      btn.disabled = true;
      try {
        const res = await api.speechSync("/v1/audio/speech", {
          model: "vieneu-v3-turbo",
          input: word,
          voice: $("speech-voice").value || undefined,
          response_format: "wav",
          sample_rate: 48000,
          phoneme_dict: { [word]: ipa },
        });
        const url = URL.createObjectURL(res.blob);
        const audio = new Audio(url);
        const revokeUrl = () => URL.revokeObjectURL(url);
        audio.addEventListener("ended", revokeUrl, { once: true });
        audio.addEventListener("error", revokeUrl, { once: true });
        audio.play().catch(revokeUrl);
        showToast(`Đã phát thử "${word}" (${Math.round(res.elapsedMs)} ms).`);
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        btn.disabled = false;
      }
    });
  });

  tbody.querySelectorAll("[data-del-dict]").forEach((btn) => {
    btn.addEventListener("click", () => {
      delete state.phonemeDict[btn.dataset.delDict];
      renderPhonemeDictTable();
    });
  });
}

function renderSystemSpecs() {
  const grid = $("system-specs-grid");
  if (!grid || !state.health) return;
  const h = state.health;
  const caps = state.models?.capabilities
    ? Object.entries(state.models.capabilities)
        .filter(([, enabled]) => enabled)
        .map(([k]) => k)
        .join(", ")
    : "-";
  const cards = [
    ["Model", h.model],
    ["Mode / Backend", `${h.mode} / ${h.backend}`],
    ["Precision / Device", `${h.precision} / ${h.device}`],
    ["Sample Rate", `${h.sample_rate} Hz (Gốc ${h.native_sample_rate} Hz)`],
    ["Batch / Streams", `Batch ${h.max_batch_size} · Streams ${h.max_streams}`],
    ["Capabilities", caps],
  ];
  grid.innerHTML = cards
    .map(
      ([label, value]) => `
      <div class="metric-cell">
        <div class="metric-label">${escapeHtml(label)}</div>
        <div class="metric-value" style="font-size: 12px; word-break: break-word;">${escapeHtml(value)}</div>
      </div>`
    )
    .join("");
}

async function runSystemBenchmark() {
  const btn = $("bench-run-btn");
  btn.disabled = true;
  $("bench-results").innerHTML = `<div class="empty-state">Đang chạy benchmark...</div>`;
  try {
    const customText = $("bench-text").value.trim();
    const res = await api.runBenchmark({
      text: customText || undefined,
      sample_rate: Number($("bench-sample-rate").value || 48000),
      format: "pcm",
    });
    const r = res.resources || {};
    $("bench-results").innerHTML = `
      <div class="row" style="margin-bottom: 0.75rem;">
        <span class="pill mono">Tổng latency: ${Math.round(res.total_latency_ms)} ms</span>
        <span class="pill mono">RAM peak: ${(r.ram_mb_peak || 0).toFixed(1)} MB</span>
        <span class="pill mono">CPU avg: ${(r.cpu_percent_avg || 0).toFixed(1)}%</span>
        ${r.gpu_name ? `<span class="pill mono">GPU: ${escapeHtml(r.gpu_name)} (VRAM ${r.vram_mb_peak ?? "-"} MB)</span>` : ""}
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Kịch bản</th>
              <th>Thời lượng</th>
              <th>Tổng hợp</th>
              <th>RTF</th>
              <th>Chars/s</th>
            </tr>
          </thead>
          <tbody>
            ${res.cases
              .map(
                (c) => `
              <tr>
                <td>${escapeHtml(c.text)}</td>
                <td class="mono">${c.audio_duration_sec.toFixed(2)}s</td>
                <td class="mono">${Math.round(c.total_latency_ms)} ms</td>
                <td class="mono">${c.realtime_factor ? c.realtime_factor.toFixed(4) : "-"}</td>
                <td class="mono">${c.chars_per_sec.toFixed(1)}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>`;
  } catch (err) {
    $("bench-results").innerHTML = `<div class="empty-state">Lỗi benchmark: ${escapeHtml(err.message)}</div>`;
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
  }
}

/* -------------------------------------------------------------------------- */
/* Bootstrap                                                                  */
/* -------------------------------------------------------------------------- */

document.addEventListener("DOMContentLoaded", () => {
  document.addEventListener("click", (ev) => {
    const disabledLink = ev.target.closest('a.btn[aria-disabled="true"]');
    if (disabledLink) {
      ev.preventDefault();
    }
  });
  initTheme();
  initApiKeyPopover();
  initTabs();
  initSpeechStudio();
  initConversation();
  initBatch();
  initVoicesAndDenoise();
  initSystemPanel();
  refreshServerState();

  window.addEventListener("beforeunload", () => {
    for (const key of ["speechObjectUrl", "convObjectUrl", "clonePreviewUrl", "denoiseOrigUrl", "denoiseCleanUrl"]) {
      if (state[key]) {
        URL.revokeObjectURL(state[key]);
        state[key] = null;
      }
    }
    for (const item of state.history) {
      URL.revokeObjectURL(item.url);
    }
    for (const url of state.batchObjectUrls) {
      URL.revokeObjectURL(url);
    }
    state.batchObjectUrls = [];
    if (state.activePlayer) {
      state.activePlayer.stop();
      state.activePlayer = null;
    }
  });
});
