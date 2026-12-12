import * as api from "../api.js";
import { AudioTransportController, blobToBase64, createPlayableAudioBlob } from "../audio.js";
import {
  $,
  escapeHtml,
  formatBytes,
  insertAtCursor,
  populateSampleRateSelect,
  revokeUrlPair,
  showToast,
  state,
  uiHooks,
} from "../state.js";

let convTransport = null;

function updateConversationCounters() {
  const pill = $("conv-count-pill");
  if (!pill) return;
  const totalChars = state.turns.reduce((acc, t) => acc + (t.text || "").trim().length, 0);
  pill.textContent = `${state.turns.length}/100 lượt · ${totalChars} ký tự`;
  pill.className = state.turns.length > 100 ? "pill pill-err mono" : "pill mono";
}

function nextAlternateVoice() {
  const lastVoice = state.turns[state.turns.length - 1]?.voice;
  const prevDifferent = [...state.turns].reverse().find((t) => t.voice && t.voice !== lastVoice)?.voice;
  if (prevDifferent && state.voices.some((v) => v.name === prevDifferent)) {
    return prevDifferent;
  }
  const second = state.voices.find((v) => v.name !== lastVoice)?.name;
  return second || state.voices[0]?.name || "Thục Đoan";
}

export function renderConversationTurns() {
  const container = $("conv-turns");
  if (!container) return;

  const voiceOptions = state.voices
    .map((v) => {
      const prefix = v.source === "custom" ? "[Custom] " : "";
      return `<option value="${escapeHtml(v.name)}">${escapeHtml(prefix + (v.label || v.name))}</option>`;
    })
    .join("");

  container.innerHTML = state.turns
    .map((turn, idx) => {
      const hasClone = Boolean(turn.refBlob);
      const isAlt = idx % 2 === 1;
      const pauseConnector =
        idx < state.turns.length - 1
          ? `
          <div class="pause-connector">
            <span class="pause-line" aria-hidden="true"></span>
            <label class="pause-pill mono" for="turn-pause-${idx}">
              <span>Nghỉ sau lượt #${idx + 1}</span>
              <input id="turn-pause-${idx}" class="input input-compact mono" type="number" min="0" max="10000" step="50" value="${turn.pause_ms ?? 350}" data-turn-pause="${idx}" />
              <span>ms</span>
            </label>
            <span class="pause-line" aria-hidden="true"></span>
          </div>`
          : "";
      return `
      <div class="turn-card ${isAlt ? "speaker-alt" : ""}" data-turn-index="${idx}">
        <div class="row-between">
          <div class="row">
            <span class="pill ${isAlt ? "pill-ok" : "pill-accent"} mono">Lượt #${idx + 1}</span>
            ${hasClone ? `<span class="pill pill-accent mono">${escapeHtml(turn.refName || "Clone clip")}</span>` : ""}
          </div>
          <div class="row">
            ${
              idx === state.turns.length - 1
                ? `<label class="section-sub" for="turn-pause-${idx}">Nghỉ cuối (ms):</label>
                   <input id="turn-pause-${idx}" class="input input-compact mono" type="number" min="0" max="10000" step="50" value="${turn.pause_ms ?? 350}" data-turn-pause="${idx}" />`
                : ""
            }
            <button type="button" class="btn btn-sm" data-turn-dup="${idx}" title="Nhân đôi lượt này">Nhân đôi</button>
            <button type="button" class="btn btn-sm" data-turn-up="${idx}" aria-label="Đưa lượt ${idx + 1} lên" ${idx === 0 ? "disabled" : ""}>↑</button>
            <button type="button" class="btn btn-sm" data-turn-down="${idx}" aria-label="Đưa lượt ${idx + 1} xuống" ${idx === state.turns.length - 1 ? "disabled" : ""}>↓</button>
            <button type="button" class="btn btn-sm btn-danger" data-turn-remove="${idx}" ${state.turns.length <= 1 ? "disabled" : ""}>Xóa</button>
          </div>
        </div>
        <div class="turn-controls">
          <div class="turn-speaker-col">
            <label class="sr-only" for="turn-voice-${idx}">Giọng cho lượt ${idx + 1}</label>
            <select id="turn-voice-${idx}" class="select" data-turn-voice="${idx}" ${hasClone ? "disabled" : ""}>${voiceOptions}</select>
            <div class="row mt-1">
              <span class="file-btn-wrap">
                <label class="btn btn-sm" for="turn-clone-${idx}">+ Clip clone</label>
                <input id="turn-clone-${idx}" type="file" accept="audio/*" class="sr-only" data-turn-clone="${idx}" />
              </span>
              ${hasClone ? `<button type="button" class="btn btn-sm" data-turn-clear-clone="${idx}">Dùng preset</button>` : ""}
            </div>
          </div>
          <div class="turn-text-col">
            <label class="sr-only" for="turn-text-${idx}">Nội dung lượt ${idx + 1}</label>
            <textarea id="turn-text-${idx}" class="textarea textarea-turn" rows="2" data-turn-text="${idx}" placeholder="Nội dung lời thoại...">${escapeHtml(turn.text)}</textarea>
          </div>
        </div>
        <div class="chip-bar">
          <button type="button" class="chip" data-turn-tag="[cười]" data-turn-idx="${idx}">[cười]</button>
          <button type="button" class="chip" data-turn-tag="[thở dài]" data-turn-idx="${idx}">[thở dài]</button>
          <button type="button" class="chip" data-turn-tag="[hắng giọng]" data-turn-idx="${idx}">[hắng giọng]</button>
        </div>
      </div>${pauseConnector}`;
    })
    .join("");

  state.turns.forEach((turn, idx) => {
    const sel = container.querySelector(`[data-turn-voice="${idx}"]`);
    if (sel) {
      if (!state.voices.some((v) => v.name === turn.voice) && state.voices[0]) {
        turn.voice = state.voices[0].name;
      }
      if (state.voices.some((v) => v.name === turn.voice)) {
        sel.value = turn.voice;
      }
    }
    sel?.addEventListener("change", (ev) => {
      state.turns[idx].voice = ev.target.value;
    });
    container.querySelector(`[data-turn-text="${idx}"]`)?.addEventListener("input", (ev) => {
      state.turns[idx].text = ev.target.value;
      updateConversationCounters();
    });
    container.querySelector(`[data-turn-pause="${idx}"]`)?.addEventListener("input", (ev) => {
      state.turns[idx].pause_ms = Number(ev.target.value || 0);
    });
    container.querySelector(`[data-turn-clone="${idx}"]`)?.addEventListener("change", (ev) => {
      const file = ev.target.files?.[0];
      if (!file) return;
      state.turns[idx].refBlob = file;
      state.turns[idx].refName = `${file.name} (${formatBytes(file.size)})`;
      renderConversationTurns();
    });
    container.querySelector(`[data-turn-clear-clone="${idx}"]`)?.addEventListener("click", () => {
      delete state.turns[idx].refBlob;
      delete state.turns[idx].refName;
      renderConversationTurns();
    });
    container.querySelector(`[data-turn-dup="${idx}"]`)?.addEventListener("click", () => {
      const clone = { ...state.turns[idx] };
      state.turns.splice(idx + 1, 0, clone);
      renderConversationTurns();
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
        const area = container.querySelector(`[data-turn-text="${idx}"]`);
        insertAtCursor(area, chip.dataset.turnTag);
        state.turns[idx].text = area.value;
      });
    });
  });

  updateConversationCounters();
}

function normalizeToken(str) {
  return String(str || "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim();
}

function resolveSpeakerName(rawName, fallbackVoice) {
  const needle = normalizeToken(rawName);
  if (!needle) return fallbackVoice;
  const match = state.voices.find((v) => {
    if (normalizeToken(v.name) === needle || normalizeToken(v.id) === needle) return true;
    return Array.isArray(v.aliases) && v.aliases.some((a) => normalizeToken(a) === needle);
  });
  if (match) return match.name;
  const partial = state.voices.find((v) => normalizeToken(v.name).includes(needle));
  return partial ? partial.name : fallbackVoice;
}

function parseDialogueScript(rawScript) {
  const lines = String(rawScript || "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  const defaultA = state.voices[0]?.name || "Thục Đoan";
  const defaultB = state.voices[1]?.name || defaultA;
  const parsed = [];
  const defaultPause = Number($("conv-pause")?.value || 350);

  lines.forEach((line, idx) => {
    const colonIdx = line.indexOf(":");
    if (colonIdx > 0 && colonIdx <= 48) {
      const speakerPart = line.slice(0, colonIdx).trim();
      const textPart = line.slice(colonIdx + 1).trim();
      if (textPart) {
        const fallback = idx % 2 === 0 ? defaultA : defaultB;
        parsed.push({
          voice: resolveSpeakerName(speakerPart, fallback),
          text: textPart,
          pause_ms: defaultPause,
        });
        return;
      }
    }
    parsed.push({
      voice: idx % 2 === 0 ? defaultA : defaultB,
      text: line,
      pause_ms: defaultPause,
    });
  });

  return parsed;
}

async function buildConversationPayload({ includeCloneData = true } = {}) {
  const validTurns = state.turns.filter((t) => (t.text || "").trim().length > 0);
  if (validTurns.length === 0) {
    throw new Error("Cần ít nhất 1 lượt thoại có nội dung.");
  }
  if (validTurns.length > 100) {
    throw new Error("Tối đa 100 lượt thoại mỗi request.");
  }

  const turns = [];
  for (const t of validTurns) {
    const item = {
      text: t.text.trim(),
      pause_ms: Number(t.pause_ms ?? 350),
    };
    if (t.refBlob) {
      item.ref_audio_base64 = includeCloneData
        ? await blobToBase64(t.refBlob)
        : "<BASE64_AUDIO_DATA>";
    } else {
      item.voice = t.voice;
    }
    turns.push(item);
  }

  const payload = {
    turns,
    default_pause_ms: Number($("conv-pause").value || 350),
    sample_rate: Number($("conv-sample-rate").value || 48000),
    response_format: $("conv-format").value || "wav",
  };

  const batchVal = $("conv-batch-size").value.trim();
  if (batchVal !== "") {
    payload.batch_size = Number(batchVal);
  }

  if ($("conv-use-sampling")?.checked && uiHooks.getSpeechSamplingOptions) {
    Object.assign(payload, uiHooks.getSpeechSamplingOptions());
  }

  return payload;
}

function stopConversation() {
  if (state.convAbortController) {
    state.convAbortController.abort();
    state.convAbortController = null;
  }
}

async function runConversation() {
  let payload;
  try {
    payload = await buildConversationPayload({ includeCloneData: true });
  } catch (err) {
    showToast(err.message, "error");
    return;
  }

  stopConversation();
  const controller = new AbortController();
  state.convAbortController = controller;
  const btn = $("conv-submit-btn");
  const stopBtn = $("conv-stop-btn");
  btn.disabled = true;
  btn.setAttribute("aria-busy", "true");
  stopBtn.disabled = false;
  $("conv-metrics").textContent = "Đang tổng hợp...";

  try {
    const res = await api.speechConversation(payload, controller.signal);
    const fmt = payload.response_format;

    revokeUrlPair("convDownloadUrl", "convPlaybackUrl");
    const downloadUrl = URL.createObjectURL(res.blob);
    const playableBlob = await createPlayableAudioBlob(res.blob, fmt, res.sampleRate);
    const playbackUrl = fmt === "wav" ? downloadUrl : URL.createObjectURL(playableBlob);
    state.convDownloadUrl = downloadUrl;
    state.convPlaybackUrl = playbackUrl;

    await convTransport?.load({
      playbackUrl,
      downloadUrl,
      downloadName: `vieneu-conversation.${fmt}`,
      format: fmt,
      blob: res.blob,
      autoplay: true,
    });

    const synText = res.synthesisMs ? ` · GPU ${Math.round(res.synthesisMs)} ms` : "";
    const reqText = res.requestId ? ` · ${res.requestId}` : "";
    $("conv-metrics").textContent = `${res.turnCount} lượt · ${res.sampleRate} Hz${synText} · Tổng ${Math.round(res.elapsedMs)} ms${reqText}`;
  } catch (err) {
    if (err.name === "AbortError") {
      $("conv-metrics").textContent = "Đã dừng";
    } else {
      $("conv-metrics").textContent = "Lỗi";
      showToast(err.message, "error");
    }
  } finally {
    state.convAbortController = null;
    btn.disabled = false;
    btn.removeAttribute("aria-busy");
    stopBtn.disabled = true;
  }
}

export function onConversationServerUpdate() {
  if (state.models?.sample_rates) {
    populateSampleRateSelect(
      $("conv-sample-rate"),
      state.models.sample_rates,
      state.health?.sample_rate || 48000
    );
  }
  const maxBs = state.health?.max_batch_size;
  if (maxBs && $("conv-batch-size")) {
    $("conv-batch-size").max = String(maxBs);
    $("conv-batch-size").placeholder = `Tối đa ${maxBs}`;
  }
  renderConversationTurns();
}

export function initConversation() {
  convTransport = new AudioTransportController({
    audioEl: $("conv-audio"),
    playBtn: $("conv-play-btn"),
    playIcon: $("conv-play-icon"),
    waveformWrap: $("conv-waveform-wrap"),
    canvas: $("conv-waveform-canvas"),
    timeEl: $("conv-time"),
    rateBtn: $("conv-rate-btn"),
    downloadLink: $("conv-download"),
    pcmNoteEl: $("conv-pcm-note"),
  });
  uiHooks.themeListeners.push(() => convTransport?.visualizer?.redraw());

  state.turns = [
    { voice: "Thục Đoan", text: "Xin chào mọi người! [cười] Hôm nay chúng ta cùng thử tính năng hội thoại nhiều giọng.", pause_ms: 350 },
    { voice: "Minh Đức", text: "Nghe mượt mà và tự nhiên lắm! Giọng đọc có thể xen kẽ Bắc và Nam dễ dàng.", pause_ms: 350 },
  ];

  $("conv-add-btn").addEventListener("click", () => {
    if (state.turns.length >= 100) {
      showToast("Đã đạt tối đa 100 lượt thoại.", "warn");
      return;
    }
    state.turns.push({
      voice: nextAlternateVoice(),
      text: "",
      pause_ms: Number($("conv-pause").value || 350),
    });
    renderConversationTurns();
    const lastIdx = state.turns.length - 1;
    $(`turn-text-${lastIdx}`)?.focus();
  });

  $("conv-sample-btn").addEventListener("click", () => {
    state.turns = [
      { voice: "Thục Đoan", text: "Ủa, hôm nay sao thấy im ắng vậy ta? [thở dài]", pause_ms: 400 },
      { voice: "Minh Đức", text: "Đang tập trung chạy benchmark đó bạn ơi! [cười]", pause_ms: 350 },
      { voice: "Thục Đoan", text: "[hắng giọng] Vậy chúng ta bắt đầu phần thử nghiệm ngay nhé.", pause_ms: 300 },
    ];
    renderConversationTurns();
  });

  const inspectConv = async () => {
    try {
      const payload = await buildConversationPayload({ includeCloneData: false });
      uiHooks.openApiInspector?.({
        title: "Conversation API (/v1/audio/conversation)",
        endpoint: "/v1/audio/conversation",
        payload,
      });
    } catch (err) {
      showToast(err.message, "error");
    }
  };
  uiHooks.inspectHandlers.conversation = inspectConv;

  $("conv-submit-btn").addEventListener("click", runConversation);
  $("conv-stop-btn").addEventListener("click", stopConversation);
  $("conv-inspect-btn").addEventListener("click", inspectConv);

  // Quick Script Import dialog
  const dialog = $("script-import-dialog");
  const scriptInput = $("script-import-text");
  const previewPill = $("script-import-preview");

  const updatePreview = () => {
    const parsed = parseDialogueScript(scriptInput.value);
    if (previewPill) {
      previewPill.textContent = `${parsed.length} lượt được nhận diện`;
    }
  };

  $("conv-import-btn")?.addEventListener("click", () => {
    updatePreview();
    dialog?.showModal();
    scriptInput?.focus();
  });

  scriptInput?.addEventListener("input", updatePreview);

  $("script-import-confirm")?.addEventListener("click", () => {
    const parsed = parseDialogueScript(scriptInput.value);
    if (parsed.length === 0) {
      showToast("Chưa có dòng thoại hợp lệ để nhập.", "error");
      return;
    }
    state.turns = parsed.slice(0, 100);
    renderConversationTurns();
    dialog?.close();
    showToast(`Đã nhập ${state.turns.length} lượt thoại.`);
  });

  $("script-import-cancel")?.addEventListener("click", () => dialog?.close());
}
