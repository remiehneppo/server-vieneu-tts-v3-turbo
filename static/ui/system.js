import * as api from "../api.js";
import {
  $,
  escapeHtml,
  populateSampleRateSelect,
  setFieldError,
  showToast,
  state,
  uiHooks,
} from "../state.js";

let telemetryTimerId = null;

function setPhonemeDirty(dirty) {
  state.phonemeDirty = dirty;
  const pill = $("dict-dirty-pill");
  if (pill) {
    pill.hidden = !dirty;
  }
}

export function updatePhonemeAuthBanner() {
  const banner = $("dict-auth-banner");
  if (!banner) return;
  banner.hidden = !state.phonemeAuthRequired;
}

export function renderPhonemeDictTable() {
  updatePhonemeAuthBanner();
  const tbody = $("dict-table-body");
  const countBadge = $("dict-count-badge");
  if (!tbody) return;

  const allEntries = Object.entries(state.phonemeDict);
  if (countBadge) {
    countBadge.textContent = `${allEntries.length} mục`;
  }

  const query = ($("dict-search")?.value || "").trim().toLowerCase();
  const entries = query
    ? allEntries.filter(([w, ipa]) => w.toLowerCase().includes(query) || ipa.toLowerCase().includes(query))
    : allEntries;

  if (entries.length === 0) {
    tbody.innerHTML = `<tr><td colspan="3" class="muted table-empty-cell">${
      allEntries.length === 0
        ? "Chưa có mục từ điển phát âm nào."
        : "Không có mục nào khớp từ khóa tìm kiếm."
    }</td></tr>`;
    return;
  }

  tbody.innerHTML = entries
    .map(
      ([word, ipa]) => `
      <tr>
        <td class="cell-strong">${escapeHtml(word)}</td>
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
      setPhonemeDirty(true);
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
          model: state.health?.model || "vieneu-v3-turbo",
          input: word,
          voice: state.selectedVoice || $("speech-voice")?.value || undefined,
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
      setPhonemeDirty(true);
      renderPhonemeDictTable();
    });
  });
}

function renderBenchmarkVoiceSelect() {
  const select = $("bench-voice");
  if (!select) return;
  const prev = select.value;
  select.innerHTML =
    `<option value="">Mặc định server</option>` +
    state.voices
      .map((v) => `<option value="${escapeHtml(v.name)}">${escapeHtml(v.label || v.name)}</option>`)
      .join("");
  if (prev && state.voices.some((v) => v.name === prev)) {
    select.value = prev;
  }
}

export function renderSystemSpecs() {
  const grid = $("system-specs-grid");
  if (!grid) return;
  if (!state.health) {
    grid.innerHTML = `
      <div class="metric-cell skeleton-cell"><div class="skeleton skeleton-line"></div></div>
      <div class="metric-cell skeleton-cell"><div class="skeleton skeleton-line"></div></div>
      <div class="metric-cell skeleton-cell"><div class="skeleton skeleton-line"></div></div>`;
    return;
  }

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
    ["Trạng thái Engine", h.loaded ? "Đã nạp sẵn" : "Chờ nạp (Idle unload)"],
    ["Sample Rate", `${h.sample_rate} Hz (Gốc ${h.native_sample_rate} Hz)`],
    ["Active Streams", `${h.active_streams ?? 0} / ${h.max_streams}`],
    ["Pending Queue", `${h.pending_requests ?? 0} / ${h.max_pending_requests ?? "-"}`],
    ["RAM RSS", h.memory_rss_mb != null ? `${h.memory_rss_mb} MB` : "Không khả dụng"],
    ["Requests / GC Trims", `${h.total_requests ?? 0} / ${h.memory_trims ?? 0}`],
    ["Custom Voices", `${h.custom_voices_count ?? 0} giọng đã lưu`],
    ["Watermark mặc định", h.apply_watermark ? "Bật" : "Tắt"],
    ["Capabilities", caps],
  ];

  grid.innerHTML = cards
    .map(
      ([label, value]) => `
      <div class="metric-cell">
        <div class="metric-label">${escapeHtml(label)}</div>
        <div class="metric-value metric-value-compact">${escapeHtml(value)}</div>
      </div>`
    )
    .join("");
}

function renderBenchmarkResults(res) {
  const container = $("bench-results");
  if (!container) return;
  if (!res || !Array.isArray(res.cases)) {
    container.innerHTML = `<div class="empty-state">Chưa có dữ liệu benchmark. Nhấn Chạy Benchmark để đo hiệu năng.</div>`;
    return;
  }

  const r = res.resources || {};
  container.innerHTML = `
    <div class="row mb-3">
      <span class="pill mono">Tổng latency: ${Math.round(res.total_latency_ms)} ms</span>
      ${
        res.first_request_latency_ms != null
          ? `<span class="pill mono">Request đầu: ${Math.round(res.first_request_latency_ms)} ms</span>`
          : ""
      }
      ${
        res.cold_start_ms != null
          ? `<span class="pill pill-accent mono">Cold start: ${Math.round(res.cold_start_ms)} ms</span>`
          : ""
      }
      <span class="pill mono">RAM peak: ${(r.ram_mb_peak || 0).toFixed(1)} MB</span>
      <span class="pill mono">CPU avg: ${(r.cpu_percent_avg || 0).toFixed(1)}%</span>
      ${
        r.gpu_name
          ? `<span class="pill mono">GPU: ${escapeHtml(r.gpu_name)} (VRAM ${r.vram_mb_peak ?? "-"} MB)</span>`
          : ""
      }
      ${res.created_at ? `<span class="pill mono">${escapeHtml(res.created_at)}</span>` : ""}
    </div>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Kịch bản</th>
            <th>Giọng</th>
            <th>Thời lượng</th>
            <th>Tổng hợp</th>
            <th>Tổng latency</th>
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
              <td class="section-sub">${escapeHtml(c.voice || "-")}</td>
              <td class="mono">${c.audio_duration_sec.toFixed(2)}s</td>
              <td class="mono">${Math.round(c.synthesis_ms)} ms</td>
              <td class="mono">${Math.round(c.total_latency_ms)} ms</td>
              <td class="mono">${c.realtime_factor ? c.realtime_factor.toFixed(4) : "-"}</td>
              <td class="mono">${c.chars_per_sec.toFixed(1)}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>`;
}

export async function loadLastBenchmark() {
  try {
    const res = await api.getLastBenchmark();
    state.lastBenchmark = res;
    renderBenchmarkResults(res);
  } catch {
    // 404 when no benchmark has run yet
  }
}

function buildBenchmarkPayload() {
  const lines = ($("bench-texts")?.value || "")
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);
  const payload = {
    sample_rate: Number($("bench-sample-rate").value || 48000),
    format: $("bench-format")?.value || "pcm",
    cold_start: Boolean($("bench-cold-start")?.checked),
  };
  const voice = $("bench-voice")?.value;
  if (voice) payload.voice = voice;
  if (lines.length === 1) payload.text = lines[0];
  else if (lines.length > 1) payload.texts = lines.slice(0, 50);
  return payload;
}

async function runSystemBenchmark() {
  const btn = $("bench-run-btn");
  btn.disabled = true;
  btn.setAttribute("aria-busy", "true");
  $("bench-results").innerHTML = `<div class="empty-state">Đang chạy benchmark...</div>`;
  try {
    const payload = buildBenchmarkPayload();
    const res = await api.runBenchmark(payload);
    state.lastBenchmark = res;
    renderBenchmarkResults(res);
    showToast("Đã hoàn tất benchmark.");
  } catch (err) {
    $("bench-results").innerHTML = `<div class="empty-state">Lỗi benchmark: ${escapeHtml(err.message)}</div>`;
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn.removeAttribute("aria-busy");
  }
}

function addPhonemeEntryFromInputs() {
  const wordEl = $("dict-word");
  const ipaEl = $("dict-ipa");
  const errEl = $("dict-add-error");
  const word = wordEl.value.trim();
  const ipa = ipaEl.value.trim();
  if (!word || !ipa) {
    setFieldError(word ? ipaEl : wordEl, errEl, "Cần nhập đủ từ gốc và phiên âm IPA.");
    (word ? ipaEl : wordEl).focus();
    showToast("Cần nhập đủ từ gốc và phiên âm IPA.", "error");
    return;
  }
  setFieldError(wordEl, errEl, "");
  setFieldError(ipaEl, errEl, "");
  state.phonemeDict[word] = ipa;
  wordEl.value = "";
  ipaEl.value = "";
  setPhonemeDirty(true);
  renderPhonemeDictTable();
  wordEl.focus();
}

export function setSystemTabActive(active) {
  if (telemetryTimerId) {
    clearInterval(telemetryTimerId);
    telemetryTimerId = null;
  }
  if (active && $("telemetry-auto-refresh")?.checked) {
    telemetryTimerId = setInterval(() => {
      refreshTelemetryOnly();
    }, 5000);
  }
}

async function refreshTelemetryOnly() {
  try {
    const health = await api.getHealth();
    state.health = health;
    renderSystemSpecs();
  } catch {
    // Silent background poll failure
  }
}

export function onSystemServerUpdate() {
  if (state.models?.sample_rates) {
    populateSampleRateSelect(
      $("bench-sample-rate"),
      state.models.sample_rates,
      state.health?.sample_rate || 48000
    );
  }
  renderBenchmarkVoiceSelect();
  renderSystemSpecs();
  renderPhonemeDictTable();
}

export function initSystemPanel() {
  $("dict-open-apikey")?.addEventListener("click", () => {
    uiHooks.openApiKeyPopover?.();
  });

  $("dict-add-btn").addEventListener("click", addPhonemeEntryFromInputs);

  for (const id of ["dict-word", "dict-ipa"]) {
    $(id)?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        addPhonemeEntryFromInputs();
      }
    });
    $(id)?.addEventListener("input", () => {
      setFieldError($(id), $("dict-add-error"), "");
    });
  }

  $("dict-sample-btn")?.addEventListener("click", () => {
    $("dict-word").value = "VieNeu";
    $("dict-ipa").value = "viˈiːnuː";
    $("dict-ipa").focus();
  });

  $("dict-search")?.addEventListener("input", renderPhonemeDictTable);

  $("dict-reload-btn").addEventListener("click", async () => {
    try {
      const res = await api.getPhonemeDict();
      state.phonemeDict = res.entries || {};
      state.phonemeAuthRequired = false;
      setPhonemeDirty(false);
      renderPhonemeDictTable();
      showToast("Đã tải lại từ điển phát âm.");
    } catch (err) {
      if (err.status === 401) {
        state.phonemeAuthRequired = true;
        updatePhonemeAuthBanner();
      }
      showToast(err.message, "error");
    }
  });

  $("dict-save-btn").addEventListener("click", async () => {
    const btn = $("dict-save-btn");
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    try {
      const res = await api.putPhonemeDict(state.phonemeDict, true);
      state.phonemeDict = res.entries || {};
      state.phonemeAuthRequired = false;
      setPhonemeDirty(false);
      renderPhonemeDictTable();
      showToast(`Đã lưu ${res.count} mục vào server.`);
    } catch (err) {
      if (err.status === 401) {
        state.phonemeAuthRequired = true;
        updatePhonemeAuthBanner();
      }
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.removeAttribute("aria-busy");
    }
  });

  $("dict-export-btn")?.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(state.phonemeDict, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "vieneu-phoneme-dict.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  $("dict-import-file")?.addEventListener("change", async (ev) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("File JSON phải là object {\"từ\": \"IPA\"}.");
      }
      let added = 0;
      for (const [k, v] of Object.entries(parsed)) {
        const key = String(k).trim();
        const val = String(v).trim();
        if (key && val) {
          state.phonemeDict[key] = val;
          added++;
        }
      }
      setPhonemeDirty(true);
      renderPhonemeDictTable();
      showToast(`Đã nhập ${added} mục (nhấn Lưu lên server để áp dụng).`);
    } catch (err) {
      showToast(`Import JSON thất bại: ${err.message}`, "error");
    } finally {
      ev.target.value = "";
    }
  });

  $("telemetry-refresh-btn")?.addEventListener("click", async () => {
    await refreshTelemetryOnly();
    showToast("Đã làm mới thông số server.");
  });

  $("telemetry-auto-refresh")?.addEventListener("change", () => {
    const isSystemActive = !$("panel-system")?.hidden;
    setSystemTabActive(isSystemActive);
  });

  const inspectBenchmark = () => {
    uiHooks.openApiInspector?.({
      title: "Benchmark API (/benchmark)",
      endpoint: "/benchmark",
      payload: buildBenchmarkPayload(),
    });
  };
  uiHooks.inspectHandlers.system = inspectBenchmark;

  $("bench-run-btn").addEventListener("click", runSystemBenchmark);
  $("bench-inspect-btn")?.addEventListener("click", inspectBenchmark);

  loadLastBenchmark();
}
