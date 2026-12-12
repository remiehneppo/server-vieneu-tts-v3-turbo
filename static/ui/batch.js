import * as api from "../api.js";
import { blobToBase64, createPlayableAudioBlob } from "../audio.js";
import {
  $,
  escapeHtml,
  formatBytes,
  insertAtCursor,
  populateSampleRateSelect,
  setFieldError,
  showToast,
  state,
  uiHooks,
} from "../state.js";

function getBatchLines() {
  return ($("batch-texts")?.value || "")
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function updateBatchCounters() {
  const lines = getBatchLines();
  const totalChars = lines.reduce((sum, s) => sum + s.length, 0);
  const pill = $("batch-line-count");
  if (!pill) return;
  pill.textContent = `${lines.length}/100 câu · ${totalChars} ký tự`;
  pill.className = lines.length > 100 ? "pill pill-err mono" : "pill mono";
  if (lines.length > 0 && lines.length <= 100) {
    setFieldError($("batch-texts"), $("batch-texts-error"), "");
  }
}

export function renderBatchVoiceSelect() {
  const select = $("batch-voice");
  if (!select) return;
  const prev = select.value;
  select.innerHTML = state.voices
    .map((v) => {
      const prefix = v.source === "custom" ? "[Custom] " : "";
      return `<option value="${escapeHtml(v.name)}">${escapeHtml(prefix + (v.label || v.name))}</option>`;
    })
    .join("");
  if (prev && state.voices.some((v) => v.name === prev)) {
    select.value = prev;
  } else {
    const def = state.voices.find((v) => v.name === "Thục Đoan") || state.voices[0];
    if (def) select.value = def.name;
  }
}

function setBatchCloneClip(blob, name) {
  state.batchCloneBlob = blob;
  state.batchCloneName = name;
  $("batch-clone-name").textContent = name;
  $("batch-clone-clear").disabled = false;
  $("batch-voice").disabled = true;
}

function clearBatchCloneClip() {
  state.batchCloneBlob = null;
  state.batchCloneName = "";
  if ($("batch-clone-file")) $("batch-clone-file").value = "";
  if ($("batch-clone-name")) $("batch-clone-name").textContent = "Đang dùng giọng chọn ở trên";
  if ($("batch-clone-clear")) $("batch-clone-clear").disabled = true;
  if ($("batch-voice")) $("batch-voice").disabled = false;
}

function buildBatchPayload({ includeCloneData = true } = {}) {
  const inputs = getBatchLines();
  const area = $("batch-texts");
  const errEl = $("batch-texts-error");
  if (inputs.length === 0) {
    setFieldError(area, errEl, "Vui lòng nhập ít nhất 1 dòng văn bản.");
    area.focus();
    throw new Error("Nhập ít nhất 1 dòng văn bản.");
  }
  if (inputs.length > 100) {
    setFieldError(area, errEl, "API giới hạn tối đa 100 câu mỗi lần chạy batch.");
    area.focus();
    throw new Error("Tối đa 100 câu mỗi batch.");
  }
  setFieldError(area, errEl, "");

  const payload = {
    inputs,
    batch_size: Number($("batch-size").value || 16),
    sample_rate: Number($("batch-sample-rate").value || 48000),
    response_format: $("batch-format").value || "wav",
  };

  if (state.batchCloneBlob) {
    if (includeCloneData) {
      payload._pendingCloneBlob = state.batchCloneBlob;
    } else {
      payload.ref_audio_base64 = "<BASE64_AUDIO_DATA>";
    }
  } else {
    payload.voice = $("batch-voice").value || undefined;
  }

  if ($("batch-use-sampling")?.checked && uiHooks.getSpeechSamplingOptions) {
    Object.assign(payload, uiHooks.getSpeechSamplingOptions());
  }

  return payload;
}

function stopBatch() {
  if (state.batchAbortController) {
    state.batchAbortController.abort();
    state.batchAbortController = null;
  }
}

let activeQueueToken = 0;

function stopSequentialPlayback() {
  activeQueueToken++;
  state.batchPlayQueueActive = false;
  const playAllBtn = $("batch-play-all");
  if (playAllBtn) {
    playAllBtn.textContent = "Phát lần lượt";
    playAllBtn.setAttribute("aria-pressed", "false");
  }
  document.querySelectorAll("#batch-results tr.is-playing").forEach((tr) => {
    tr.classList.remove("is-playing");
  });
  document.querySelectorAll("#batch-results audio").forEach((a) => {
    try {
      a.pause();
      a.currentTime = 0;
    } catch {
      // Ignore audio pause errors
    }
  });
}

async function playBatchSequentially() {
  if (state.batchPlayQueueActive) {
    stopSequentialPlayback();
    return;
  }
  const players = Array.from(document.querySelectorAll("#batch-results audio"));
  if (players.length === 0) return;

  const token = ++activeQueueToken;
  state.batchPlayQueueActive = true;
  const playAllBtn = $("batch-play-all");
  if (playAllBtn) {
    playAllBtn.textContent = "Dừng phát";
    playAllBtn.setAttribute("aria-pressed", "true");
  }

  for (const audioEl of players) {
    if (token !== activeQueueToken) break;
    const row = audioEl.closest("tr");
    document.querySelectorAll("#batch-results tr.is-playing").forEach((r) => r.classList.remove("is-playing"));
    row?.classList.add("is-playing");

    await new Promise((resolve) => {
      const done = () => {
        audioEl.removeEventListener("ended", done);
        audioEl.removeEventListener("error", done);
        resolve();
      };
      audioEl.addEventListener("ended", done, { once: true });
      audioEl.addEventListener("error", done, { once: true });
      audioEl.currentTime = 0;
      audioEl.play().catch(done);
    });
  }

  if (token === activeQueueToken) {
    stopSequentialPlayback();
  }
}

async function runBatch() {
  let payload;
  try {
    payload = buildBatchPayload({ includeCloneData: true });
  } catch (err) {
    showToast(err.message, "error");
    return;
  }

  stopSequentialPlayback();
  stopBatch();
  const controller = new AbortController();
  state.batchAbortController = controller;
  const btn = $("batch-submit-btn");
  const stopBtn = $("batch-stop-btn");
  btn.disabled = true;
  btn.setAttribute("aria-busy", "true");
  stopBtn.disabled = false;
  $("batch-summary").textContent = `Đang tổng hợp ${payload.inputs.length} câu...`;

  try {
    if (payload._pendingCloneBlob) {
      payload.ref_audio_base64 = await blobToBase64(payload._pendingCloneBlob);
      delete payload._pendingCloneBlob;
    }

    const res = await api.speechBatch(payload, controller.signal);
    const rtf = res.realtime_factor ? res.realtime_factor.toFixed(3) : "-";
    $("batch-summary").textContent = `${res.count} câu · tổng ${res.total_audio_duration_sec.toFixed(2)}s audio · xử lý ${Math.round(res.synthesis_ms)} ms · RTF ${rtf}`;

    for (const oldUrl of state.batchObjectUrls) {
      URL.revokeObjectURL(oldUrl);
    }
    state.batchObjectUrls = [];

    const fmt = (res.format || payload.response_format || "wav").toLowerCase();
    const sr = Number(res.sample_rate || payload.sample_rate || 48000);

    const prepared = [];
    for (const item of res.items) {
      const bin = atob(item.audio_base64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) {
        bytes[i] = bin.charCodeAt(i);
      }
      const rawBlob = new Blob([bytes], { type: fmt === "wav" ? "audio/wav" : "audio/pcm" });
      const downloadUrl = URL.createObjectURL(rawBlob);
      state.batchObjectUrls.push(downloadUrl);

      let playbackUrl = downloadUrl;
      if (fmt === "pcm") {
        const playable = await createPlayableAudioBlob(rawBlob, "pcm", sr);
        playbackUrl = URL.createObjectURL(playable);
        state.batchObjectUrls.push(playbackUrl);
      }
      prepared.push({ item, downloadUrl, playbackUrl });
    }

    $("batch-results").innerHTML = `
      <div class="row-between mb-3">
        <span class="section-sub mono">${escapeHtml(res.voice)} · ${sr} Hz · ${fmt.toUpperCase()}</span>
        <div class="row">
          <button id="batch-play-all" type="button" class="btn btn-sm" aria-pressed="false">Phát lần lượt</button>
          <button id="batch-download-all" type="button" class="btn btn-sm">Tải tất cả</button>
        </div>
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>#</th>
              <th>Nội dung</th>
              <th>Thời lượng</th>
              <th>Kích thước</th>
              <th>Nghe / Tải</th>
            </tr>
          </thead>
          <tbody>
            ${prepared
              .map(
                ({ item, downloadUrl, playbackUrl }) => `
              <tr>
                <td class="mono">${item.index + 1}</td>
                <td>${escapeHtml(item.text)}</td>
                <td class="mono">${item.audio_duration_sec.toFixed(2)}s</td>
                <td class="mono">${formatBytes(item.audio_bytes)}</td>
                <td>
                  <div class="row">
                    <audio class="batch-audio" controls src="${playbackUrl}"></audio>
                    <a class="btn btn-sm" href="${downloadUrl}" download="batch-${item.index + 1}.${fmt}" data-batch-dl>Tải</a>
                  </div>
                </td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>`;

    $("batch-play-all")?.addEventListener("click", playBatchSequentially);
    $("batch-download-all")?.addEventListener("click", () => {
      const links = Array.from(document.querySelectorAll("#batch-results [data-batch-dl]"));
      links.forEach((a, idx) => {
        setTimeout(() => a.click(), idx * 140);
      });
      showToast(`Đang tải ${links.length} file audio...`);
    });
  } catch (err) {
    if (err.name === "AbortError") {
      $("batch-summary").textContent = "Đã dừng";
    } else {
      $("batch-summary").textContent = "Lỗi";
      showToast(err.message, "error");
    }
  } finally {
    state.batchAbortController = null;
    btn.disabled = false;
    btn.removeAttribute("aria-busy");
    stopBtn.disabled = true;
  }
}

export function onBatchServerUpdate() {
  if (state.models?.sample_rates) {
    populateSampleRateSelect(
      $("batch-sample-rate"),
      state.models.sample_rates,
      state.health?.sample_rate || 48000
    );
  }
  const maxBs = state.health?.max_batch_size;
  if (maxBs && $("batch-size")) {
    $("batch-size").max = String(maxBs);
    if (Number($("batch-size").value) > maxBs) {
      $("batch-size").value = String(maxBs);
    }
    const hint = $("batch-max-hint");
    if (hint) hint.textContent = `Server giới hạn ${maxBs}`;
  }
  renderBatchVoiceSelect();
}

export function initBatch() {
  const area = $("batch-texts");
  area.addEventListener("input", updateBatchCounters);

  $("batch-tag-bar")?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-batch-tag]");
    if (!btn) return;
    insertAtCursor(area, btn.dataset.batchTag);
  });

  $("batch-sample-btn")?.addEventListener("click", () => {
    area.value = [
      "Xin chào cả nhà! [cười]",
      "Hôm nay hệ thống hỗ trợ xuất âm thanh 48 kHz mượt mà.",
      "VieNeu TTS xử lý song ngữ Việt và English rất tự nhiên.",
    ].join("\n");
    updateBatchCounters();
    area.focus();
  });

  $("batch-clear-btn")?.addEventListener("click", () => {
    area.value = "";
    updateBatchCounters();
    area.focus();
  });

  $("batch-txt-file")?.addEventListener("change", async (ev) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    try {
      const content = await file.text();
      area.value = content;
      updateBatchCounters();
      showToast(`Đã nạp văn bản từ ${file.name}.`);
    } catch (err) {
      showToast(`Không đọc được file: ${err.message}`, "error");
    } finally {
      ev.target.value = "";
    }
  });

  $("batch-clone-file")?.addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) setBatchCloneClip(file, `${file.name} (${formatBytes(file.size)})`);
  });

  $("batch-use-speech-clone")?.addEventListener("click", () => {
    if (!state.cloneBlob) {
      showToast("Tab Tổng hợp chưa chọn clip clone mẫu nào.", "warn");
      return;
    }
    setBatchCloneClip(state.cloneBlob, state.cloneName || "clip-tu-tong-hop.wav");
    showToast("Đã dùng clip clone từ tab Tổng hợp.");
  });

  $("batch-clone-clear")?.addEventListener("click", clearBatchCloneClip);

  const inspectBatch = () => {
    try {
      const payload = buildBatchPayload({ includeCloneData: false });
      uiHooks.openApiInspector?.({
        title: "Batch API (/v1/audio/speech/batch)",
        endpoint: "/v1/audio/speech/batch",
        payload,
      });
    } catch (err) {
      showToast(err.message, "error");
    }
  };
  uiHooks.inspectHandlers.batch = inspectBatch;

  $("batch-submit-btn").addEventListener("click", runBatch);
  $("batch-stop-btn").addEventListener("click", stopBatch);
  $("batch-inspect-btn")?.addEventListener("click", inspectBatch);

  updateBatchCounters();
}
