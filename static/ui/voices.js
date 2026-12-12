import * as api from "../api.js";
import {
  $,
  bindDropzone,
  bindMicButton,
  escapeHtml,
  formatBytes,
  formatGender,
  formatRegion,
  previewVoice,
  setFieldError,
  showToast,
  state,
  uiHooks,
} from "../state.js";

const VOICE_NAME_REGEX = /^[\p{L}\p{N}][\p{L}\p{N} _.\-]{0,63}$/u;

function setEnrollClip(blob, label) {
  if (state.enrollPreviewUrl) {
    URL.revokeObjectURL(state.enrollPreviewUrl);
  }
  state.enrollBlob = blob;
  state.enrollPreviewUrl = URL.createObjectURL(blob);
  $("enroll-file-name").textContent = label;
  const preview = $("enroll-preview");
  preview.src = state.enrollPreviewUrl;
  preview.hidden = false;
  $("enroll-clip-clear").disabled = false;
  setFieldError($("enroll-file"), $("enroll-clip-error"), "");
}

function clearEnrollClip() {
  if (state.enrollPreviewUrl) {
    URL.revokeObjectURL(state.enrollPreviewUrl);
    state.enrollPreviewUrl = null;
  }
  state.enrollBlob = null;
  if ($("enroll-file")) $("enroll-file").value = "";
  if ($("enroll-file-name")) $("enroll-file-name").textContent = "Chưa chọn clip mẫu";
  if ($("enroll-rec-status")) $("enroll-rec-status").textContent = "";
  const preview = $("enroll-preview");
  if (preview) {
    preview.removeAttribute("src");
    preview.hidden = true;
  }
  if ($("enroll-clip-clear")) $("enroll-clip-clear").disabled = true;
}

export function preloadEnrollClip(blob, label) {
  if (!blob) return;
  setEnrollClip(blob, label || `audio-clip.wav (${formatBytes(blob.size)})`);
}

function setDenoiseInputClip(blob, label) {
  state.denoiseBlob = blob;
  $("denoise-file-name").textContent = label;
  if (state.denoiseOrigUrl) URL.revokeObjectURL(state.denoiseOrigUrl);
  state.denoiseOrigUrl = URL.createObjectURL(blob);
  $("denoise-orig-audio").src = state.denoiseOrigUrl;
  setFieldError($("denoise-file"), $("denoise-file-error"), "");
}

function validateEnrollForm() {
  const nameEl = $("enroll-name");
  const descEl = $("enroll-desc");
  const clipInput = $("enroll-file");
  const name = nameEl.value.trim();
  const desc = descEl.value.trim();

  let firstInvalid = null;

  if (!name) {
    setFieldError(nameEl, $("enroll-name-error"), "Vui lòng nhập tên giọng mới.");
    firstInvalid = firstInvalid || nameEl;
  } else if (!VOICE_NAME_REGEX.test(name)) {
    setFieldError(
      nameEl,
      $("enroll-name-error"),
      "Tên giọng 1-64 ký tự, bắt đầu bằng chữ/số và chỉ chứa chữ, số, khoảng trắng, '.', '-', '_'."
    );
    firstInvalid = firstInvalid || nameEl;
  } else if (state.voices.some((v) => v.source !== "custom" && v.name.toLowerCase() === name.toLowerCase())) {
    setFieldError(nameEl, $("enroll-name-error"), `'${name}' trùng với giọng preset có sẵn, hãy chọn tên khác.`);
    firstInvalid = firstInvalid || nameEl;
  } else {
    setFieldError(nameEl, $("enroll-name-error"), "");
  }

  if (desc.length > 128) {
    setFieldError(descEl, $("enroll-desc-error"), "Mô tả tối đa 128 ký tự.");
    firstInvalid = firstInvalid || descEl;
  } else {
    setFieldError(descEl, $("enroll-desc-error"), "");
  }

  if (!state.enrollBlob) {
    setFieldError(clipInput, $("enroll-clip-error"), "Cần chọn file audio hoặc ghi âm clip mẫu (3-8 giây).");
    firstInvalid = firstInvalid || $("enroll-record-btn");
  } else {
    setFieldError(clipInput, $("enroll-clip-error"), "");
  }

  if (firstInvalid) {
    firstInvalid.focus();
    return false;
  }
  return true;
}

export function renderVoicesLibrary() {
  const tbody = $("voices-table-body");
  const countBadge = $("library-count-badge");
  if (!tbody) return;

  const query = ($("library-search")?.value || "").trim().toLowerCase();
  const rows = state.voices.filter((v) => {
    const src = v.source || "preset";
    if (state.libraryFilter !== "all" && src !== state.libraryFilter) return false;
    if (state.libraryRegionFilter !== "all" && v.region !== state.libraryRegionFilter) return false;
    if (!query) return true;
    return `${v.name} ${v.label || ""} ${v.region || ""} ${v.gender || ""} ${v.description || ""}`
      .toLowerCase()
      .includes(query);
  });

  if (countBadge) {
    countBadge.textContent = `${rows.length}/${state.voices.length} giọng`;
  }

  if (rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted table-empty-cell">Không có giọng nào khớp điều kiện lọc.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map((v) => {
      const isCustom = v.source === "custom";
      const isConfirming = state.pendingDeleteVoice === v.name;
      const badge = isCustom
        ? `<span class="pill pill-accent">Custom</span>`
        : `<span class="pill">Preset</span>`;
      const regionText = formatRegion(v.region);
      const genderText = formatGender(v.gender);
      const originMeta =
        regionText === "-" && genderText === "-" ? "-" : `${regionText} · ${genderText}`;

      const deleteGroup = isCustom
        ? isConfirming
          ? `<button type="button" class="btn btn-sm btn-danger" data-confirm-delete="${escapeHtml(v.name)}">Xác nhận xóa</button>
             <button type="button" class="btn btn-sm" data-cancel-delete="${escapeHtml(v.name)}">Hủy</button>`
          : `<button type="button" class="btn btn-sm btn-danger" data-delete-voice="${escapeHtml(v.name)}">Xóa</button>`
        : "";

      return `
        <tr>
          <td class="cell-strong">${escapeHtml(v.name)}</td>
          <td>${escapeHtml(v.label || v.description || "-")}</td>
          <td class="mono">${escapeHtml(originMeta)}</td>
          <td>${badge}</td>
          <td>
            <div class="row">
              <button type="button" class="btn btn-sm" data-lib-preview="${escapeHtml(v.name)}" aria-pressed="false">Nghe thử</button>
              <button type="button" class="btn btn-sm" data-use-voice="${escapeHtml(v.name)}">Dùng</button>
              ${deleteGroup}
            </div>
          </td>
        </tr>`;
    })
    .join("");

  tbody.querySelectorAll("[data-lib-preview]").forEach((btn) => {
    btn.addEventListener("click", () => {
      previewVoice(btn.dataset.libPreview, btn);
    });
  });

  tbody.querySelectorAll("[data-use-voice]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const name = btn.dataset.useVoice;
      uiHooks.selectSpeechVoice?.(name);
      uiHooks.switchTab?.("speech");
      showToast(`Đã chọn giọng "${name}".`);
    });
  });

  tbody.querySelectorAll("[data-delete-voice]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.pendingDeleteVoice = btn.dataset.deleteVoice;
      renderVoicesLibrary();
    });
  });

  tbody.querySelectorAll("[data-cancel-delete]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.pendingDeleteVoice = null;
      renderVoicesLibrary();
    });
  });

  tbody.querySelectorAll("[data-confirm-delete]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const name = btn.dataset.confirmDelete;
      btn.disabled = true;
      try {
        await api.deleteVoice(name, true);
        state.pendingDeleteVoice = null;
        if (state.selectedVoice === name) state.selectedVoice = "";
        const cachedUrl = state.voicePreviewCache.get(name);
        if (cachedUrl) {
          URL.revokeObjectURL(cachedUrl);
          state.voicePreviewCache.delete(name);
        }
        showToast(`Đã xóa giọng "${name}".`);
        await uiHooks.refreshServerState?.();
      } catch (err) {
        btn.disabled = false;
        showToast(err.message, "error");
      }
    });
  });
}

export function initVoicesAndDenoise() {
  uiHooks.preloadEnrollClip = preloadEnrollClip;
  uiHooks.inspectHandlers.voices = () => {
    const name = ($("enroll-name")?.value || "").trim() || "GiongStudio01";
    const description = ($("enroll-desc")?.value || "").trim() || undefined;
    uiHooks.openApiInspector?.({
      title: "Voice Enrollment API (/v1/voices)",
      endpoint: "/v1/voices",
      payload: {
        name,
        description,
        ref_audio_base64: "<BASE64_AUDIO_DATA>",
        denoise: Boolean($("enroll-denoise")?.checked),
        persist: Boolean($("enroll-persist")?.checked),
      },
    });
  };

  bindDropzone($("enroll-dropzone"), $("enroll-file"), (file) => {
    setEnrollClip(file, `${file.name} (${formatBytes(file.size)})`);
  });

  $("enroll-file").addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) setEnrollClip(file, `${file.name} (${formatBytes(file.size)})`);
  });

  $("enroll-clip-clear")?.addEventListener("click", clearEnrollClip);

  bindMicButton($("enroll-record-btn"), {
    statusEl: $("enroll-rec-status"),
    onRecorded: (wavBlob) => {
      setEnrollClip(wavBlob, `mic-enroll.wav (${formatBytes(wavBlob.size)})`);
    },
  });

  $("enroll-name").addEventListener("input", () => {
    setFieldError($("enroll-name"), $("enroll-name-error"), "");
  });
  $("enroll-desc").addEventListener("input", () => {
    setFieldError($("enroll-desc"), $("enroll-desc-error"), "");
  });

  $("enroll-submit-btn").addEventListener("click", async () => {
    if (!validateEnrollForm()) return;

    const name = $("enroll-name").value.trim();
    const btn = $("enroll-submit-btn");
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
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
      clearEnrollClip();
      await uiHooks.refreshServerState?.();
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.removeAttribute("aria-busy");
    }
  });

  // Denoise section
  bindDropzone($("denoise-dropzone"), $("denoise-file"), (file) => {
    setDenoiseInputClip(file, `${file.name} (${formatBytes(file.size)})`);
  });

  $("denoise-file").addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) setDenoiseInputClip(file, `${file.name} (${formatBytes(file.size)})`);
  });

  bindMicButton($("denoise-record-btn"), {
    onRecorded: (wavBlob) => {
      setDenoiseInputClip(wavBlob, `mic-noisy.wav (${formatBytes(wavBlob.size)})`);
    },
  });

  $("denoise-submit-btn").addEventListener("click", async () => {
    if (!state.denoiseBlob) {
      setFieldError($("denoise-file"), $("denoise-file-error"), "Vui lòng chọn hoặc ghi âm file cần lọc nhiễu.");
      $("denoise-file")?.focus();
      showToast("Vui lòng chọn file audio cần lọc nhiễu.", "error");
      return;
    }
    const btn = $("denoise-submit-btn");
    btn.disabled = true;
    btn.setAttribute("aria-busy", "true");
    try {
      const res = await api.denoiseAudio({ blob: state.denoiseBlob });
      state.denoiseCleanBlob = res.blob;
      if (state.denoiseCleanUrl) URL.revokeObjectURL(state.denoiseCleanUrl);
      state.denoiseCleanUrl = URL.createObjectURL(res.blob);
      $("denoise-clean-audio").src = state.denoiseCleanUrl;
      const dl = $("denoise-download");
      dl.href = state.denoiseCleanUrl;
      dl.setAttribute("aria-disabled", "false");
      $("denoise-to-enroll").disabled = false;
      $("denoise-to-clone").disabled = false;
      showToast(`Đã lọc nhiễu (${res.sampleRate} Hz).`);
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.removeAttribute("aria-busy");
    }
  });

  $("denoise-to-enroll")?.addEventListener("click", () => {
    if (!state.denoiseCleanBlob) return;
    preloadEnrollClip(state.denoiseCleanBlob, `cleaned.wav (${formatBytes(state.denoiseCleanBlob.size)})`);
    $("enroll-name")?.focus();
    showToast("Đã chuyển bản sạch sang form Đăng ký giọng.");
  });

  $("denoise-to-clone")?.addEventListener("click", () => {
    if (!state.denoiseCleanBlob) return;
    uiHooks.setSpeechCloneClip?.(
      state.denoiseCleanBlob,
      `cleaned.wav (${formatBytes(state.denoiseCleanBlob.size)})`
    );
    uiHooks.switchTab?.("speech");
    showToast("Đã nạp bản sạch làm clip Voice Cloning.");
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

  $("library-region-bar")?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-lib-region]");
    if (!btn) return;
    state.libraryRegionFilter = btn.dataset.libRegion;
    for (const el of $("library-region-bar").querySelectorAll("[data-lib-region]")) {
      el.setAttribute("aria-pressed", String(el === btn));
    }
    renderVoicesLibrary();
  });
}
