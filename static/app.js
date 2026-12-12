import * as api from "./api.js";
import {
  $,
  revokeAllObjectUrls,
  showToast,
  state,
  uiHooks,
} from "./state.js";
import {
  getVisualizer,
  initSpeechStudio,
  onSpeechServerUpdate,
} from "./ui/speech.js";
import {
  initConversation,
  onConversationServerUpdate,
} from "./ui/conversation.js";
import {
  initBatch,
  onBatchServerUpdate,
} from "./ui/batch.js";
import {
  initVoicesAndDenoise,
  renderVoicesLibrary,
} from "./ui/voices.js";
import {
  initSystemPanel,
  onSystemServerUpdate,
  renderPhonemeDictTable,
  renderSystemSpecs,
  setSystemTabActive,
  updatePhonemeAuthBanner,
} from "./ui/system.js";

const TAB_TITLES = {
  speech: "Tổng hợp · VieNeu TTS Studio",
  conversation: "Hội thoại · VieNeu TTS Studio",
  batch: "Hàng loạt · VieNeu TTS Studio",
  voices: "Giọng nói & Lọc nhiễu · VieNeu TTS Studio",
  system: "Từ điển & Hệ thống · VieNeu TTS Studio",
};

function applyTheme(theme) {
  if (theme === "dark") {
    document.documentElement.dataset.theme = "dark";
    $("theme-toggle").textContent = "Giao diện: Tối";
  } else {
    delete document.documentElement.dataset.theme;
    $("theme-toggle").textContent = "Giao diện: Sáng";
  }
  getVisualizer()?.drawIdle();
}

function initTheme() {
  const saved = localStorage.getItem("vieneu_theme") || "light";
  applyTheme(saved);
  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    localStorage.setItem("vieneu_theme", next);
  });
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

  const openPopover = () => {
    popover.hidden = false;
    toggle.setAttribute("aria-expanded", "true");
    input.focus();
  };

  const closePopover = ({ restoreFocus = false } = {}) => {
    if (popover.hidden) return;
    popover.hidden = true;
    toggle.setAttribute("aria-expanded", "false");
    if (restoreFocus) toggle.focus();
  };

  uiHooks.openApiKeyPopover = openPopover;

  toggle.addEventListener("click", () => {
    if (popover.hidden) openPopover();
    else closePopover();
  });

  const saveKey = () => {
    api.setApiKey(input.value.trim());
    updateLabel();
    closePopover({ restoreFocus: true });
    showToast("Đã lưu API Key cho phiên hiện tại.");
    refreshServerState();
  };

  $("apikey-save").addEventListener("click", saveKey);
  input.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      saveKey();
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      closePopover({ restoreFocus: true });
    }
  });

  $("apikey-clear").addEventListener("click", () => {
    input.value = "";
    api.setApiKey("");
    updateLabel();
    closePopover({ restoreFocus: true });
    showToast("Đã xóa API Key.");
    refreshServerState();
  });

  document.addEventListener("click", (ev) => {
    if (!popover.hidden && !popover.contains(ev.target) && ev.target !== toggle) {
      closePopover();
    }
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && !popover.hidden) {
      ev.preventDefault();
      closePopover({ restoreFocus: true });
    }
  });
}

function initTabs() {
  const tabs = Array.from(document.querySelectorAll('.tabbar [role="tab"]'));

  const activate = (tab, { updateHash = true } = {}) => {
    if (!tab) return;
    const target = tab.dataset.tab;
    for (const t of tabs) {
      const active = t === tab;
      t.setAttribute("aria-selected", String(active));
      t.tabIndex = active ? 0 : -1;
      $(`panel-${t.dataset.tab}`).hidden = !active;
    }
    document.title = TAB_TITLES[target] || "VieNeu TTS Studio";
    setSystemTabActive(target === "system");
    if (target === "system") {
      renderSystemSpecs();
    }
    if (updateHash && window.location.hash !== `#${target}`) {
      history.replaceState(null, "", `#${target}`);
    }
  };

  uiHooks.switchTab = (name) => {
    const tab = tabs.find((t) => t.dataset.tab === name);
    if (tab) activate(tab);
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

  const initialHash = window.location.hash.replace(/^#/, "");
  const initialTab = tabs.find((t) => t.dataset.tab === initialHash) || tabs[0];
  activate(initialTab, { updateHash: false });
}

function initApiInspector() {
  const dialog = $("curl-dialog");
  const titleEl = $("curl-dialog-title");
  const endpointEl = $("curl-dialog-endpoint");
  const curlBlock = $("curl-code-block");
  const jsonBlock = $("json-code-block");

  const copyText = async (text, label) => {
    try {
      await navigator.clipboard.writeText(text);
      showToast(`Đã sao chép ${label}.`);
    } catch {
      showToast(`Không tự động sao chép được — hãy copy thủ công.`, "warn");
    }
  };

  uiHooks.openApiInspector = ({ title, endpoint, payload }) => {
    const cleanPayload = api.sanitizePayloadForDisplay(payload);
    titleEl.textContent = title || "API Request Inspector";
    endpointEl.textContent = `POST ${endpoint}`;
    curlBlock.textContent = api.buildCurlSnippet(endpoint, cleanPayload);
    jsonBlock.textContent = JSON.stringify(cleanPayload, null, 2);
    dialog.showModal();
  };

  $("curl-dialog-close").addEventListener("click", () => dialog.close());
  $("curl-copy-btn").addEventListener("click", () => copyText(curlBlock.textContent, "lệnh cURL"));
  $("json-copy-btn").addEventListener("click", () => copyText(jsonBlock.textContent, "JSON payload"));
}

export async function refreshServerState() {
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

    pill.className = "pill pill-btn pill-ok";
    const loadedLabel = health.loaded ? "Ready" : "Idle";
    healthText.textContent = `Online (${loadedLabel}) · ${health.device} (${health.backend}) · ${health.sample_rate} Hz`;
    $("model-badge").textContent = `${health.mode || "v3turbo"} · ${health.native_sample_rate || health.sample_rate} Hz`;

    onSpeechServerUpdate();
    onConversationServerUpdate();
    onBatchServerUpdate();
    renderVoicesLibrary();
    onSystemServerUpdate();

    try {
      const dictRes = await api.getPhonemeDict();
      state.phonemeDict = dictRes.entries || {};
      state.phonemeAuthRequired = false;
      renderPhonemeDictTable();
    } catch (err) {
      state.phonemeAuthRequired = err.status === 401;
      updatePhonemeAuthBanner();
    }
  } catch (err) {
    pill.className = "pill pill-btn pill-err";
    healthText.textContent = `Lỗi kết nối: ${err.message}`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  uiHooks.refreshServerState = refreshServerState;

  document.addEventListener("click", (ev) => {
    const disabledLink = ev.target.closest('a.btn[aria-disabled="true"]');
    if (disabledLink) {
      ev.preventDefault();
    }
  });

  $("health-pill")?.addEventListener("click", () => {
    refreshServerState();
    showToast("Đang cập nhật trạng thái server...");
  });

  initTheme();
  initApiKeyPopover();
  initApiInspector();
  initSpeechStudio();
  initConversation();
  initBatch();
  initVoicesAndDenoise();
  initSystemPanel();
  initTabs();
  refreshServerState();

  window.addEventListener("beforeunload", revokeAllObjectUrls);
});
