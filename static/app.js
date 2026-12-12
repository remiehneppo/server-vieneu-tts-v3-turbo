import * as api from "./api.js";
import {
  $,
  revokeAllObjectUrls,
  showToast,
  state,
  uiHooks,
} from "./state.js";
import {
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

const TAB_META = {
  speech: {
    pageTitle: "Studio · VieNeu TTS Studio",
    heading: "Studio Tổng hợp",
    sub: "Soạn kịch bản, chọn giọng hoặc clone tức thì và nghe trực tiếp qua transport desk.",
  },
  conversation: {
    pageTitle: "Hội thoại · VieNeu TTS Studio",
    heading: "Hội thoại nhiều giọng nói",
    sub: "Xây dựng podcast và đối thoại nhiều lượt với khoảng nghỉ chỉnh tại chỗ.",
  },
  batch: {
    pageTitle: "Hàng loạt · VieNeu TTS Studio",
    heading: "Tổng hợp hàng loạt",
    sub: "Chạy infer_batch() cho tối đa 100 câu trên cùng giọng hoặc clip clone.",
  },
  voices: {
    pageTitle: "Giọng nói & Lọc nhiễu · VieNeu TTS Studio",
    heading: "Giọng nói & Lọc nhiễu",
    sub: "Đăng ký giọng lâu dài, làm sạch audio tạp âm và quản lý thư viện giọng.",
  },
  system: {
    pageTitle: "Từ điển & Hệ thống · VieNeu TTS Studio",
    heading: "Từ điển & Hệ thống",
    sub: "Chỉnh từ điển phát âm IPA, theo dõi telemetry trực tiếp và benchmark.",
  },
};

const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), input:not([disabled]):not([type="hidden"]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

function getFocusableElements(container) {
  if (!container) return [];
  return Array.from(container.querySelectorAll(FOCUSABLE_SELECTOR)).filter((el) => {
    if (el.closest("[hidden], [inert]")) return false;
    const style = window.getComputedStyle(el);
    return style.display !== "none" && style.visibility !== "hidden";
  });
}

function trapTabKey(container, ev) {
  if (ev.key !== "Tab") return;
  const focusables = getFocusableElements(container);
  if (focusables.length === 0) return;
  const first = focusables[0];
  const last = focusables[focusables.length - 1];
  if (ev.shiftKey && (document.activeElement === first || !container.contains(document.activeElement))) {
    ev.preventDefault();
    last.focus();
  } else if (!ev.shiftKey && document.activeElement === last) {
    ev.preventDefault();
    first.focus();
  }
}

function notifyThemeListeners() {
  for (const fn of uiHooks.themeListeners) {
    fn();
  }
}

function applyTheme(mode) {
  const valid = ["system", "light", "dark"].includes(mode) ? mode : "system";
  if (valid === "system") {
    delete document.documentElement.dataset.theme;
  } else {
    document.documentElement.dataset.theme = valid;
  }
  document.querySelectorAll("[data-theme-choice]").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(btn.dataset.themeChoice === valid));
  });
  notifyThemeListeners();
}

function initTheme() {
  const saved = localStorage.getItem("vieneu_theme") || "system";
  applyTheme(saved);

  $("theme-switcher")?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-theme-choice]");
    if (!btn) return;
    const mode = btn.dataset.themeChoice;
    applyTheme(mode);
    localStorage.setItem("vieneu_theme", mode);
  });

  const media = window.matchMedia?.("(prefers-color-scheme: dark)");
  media?.addEventListener?.("change", () => {
    if (!document.documentElement.dataset.theme) {
      notifyThemeListeners();
    }
  });
}

function initSidebarShell() {
  const shell = $("app-shell");
  const sidebar = $("app-sidebar");
  const mainCol = document.querySelector(".main-column");
  const backdrop = $("sidebar-backdrop");
  const collapseBtn = $("sidebar-collapse-btn");
  const mobileBtn = $("sidebar-mobile-btn");
  const mobileMedia = window.matchMedia?.("(max-width: 960px)");

  const savedCollapsed = localStorage.getItem("vieneu_sidebar_collapsed") === "true";
  if (savedCollapsed && shell) {
    shell.classList.add("is-collapsed");
    collapseBtn?.setAttribute("aria-expanded", "false");
  }

  collapseBtn?.addEventListener("click", () => {
    const collapsed = shell.classList.toggle("is-collapsed");
    collapseBtn.setAttribute("aria-expanded", String(!collapsed));
    localStorage.setItem("vieneu_sidebar_collapsed", String(collapsed));
  });

  const syncSidebarInert = () => {
    if (!sidebar) return;
    const isMobile = Boolean(mobileMedia?.matches);
    const isOpen = sidebar.classList.contains("is-open");
    sidebar.inert = isMobile && !isOpen;
    if (mainCol) {
      mainCol.inert = isMobile && isOpen;
    }
  };

  const openMobileSidebar = () => {
    sidebar?.classList.add("is-open");
    backdrop?.classList.add("is-open");
    mobileBtn?.setAttribute("aria-expanded", "true");
    syncSidebarInert();
    const activeTab = sidebar?.querySelector('.nav-item[aria-selected="true"]') || sidebar?.querySelector(".nav-item");
    activeTab?.focus();
  };

  const closeMobileSidebar = ({ restoreFocus = false } = {}) => {
    if (!sidebar?.classList.contains("is-open")) {
      syncSidebarInert();
      return;
    }
    sidebar.classList.remove("is-open");
    backdrop?.classList.remove("is-open");
    mobileBtn?.setAttribute("aria-expanded", "false");
    syncSidebarInert();
    if (restoreFocus) mobileBtn?.focus();
  };

  mobileBtn?.addEventListener("click", () => {
    if (sidebar?.classList.contains("is-open")) closeMobileSidebar({ restoreFocus: true });
    else openMobileSidebar();
  });

  backdrop?.addEventListener("click", () => closeMobileSidebar({ restoreFocus: true }));
  mobileMedia?.addEventListener?.("change", () => {
    if (!mobileMedia.matches) {
      sidebar?.classList.remove("is-open");
      backdrop?.classList.remove("is-open");
      mobileBtn?.setAttribute("aria-expanded", "false");
    }
    syncSidebarInert();
  });

  document.addEventListener("keydown", (ev) => {
    if (!mobileMedia?.matches || !sidebar?.classList.contains("is-open")) return;
    if (ev.key === "Escape") {
      ev.preventDefault();
      closeMobileSidebar({ restoreFocus: true });
    } else {
      trapTabKey(sidebar, ev);
    }
  });

  syncSidebarInert();
  uiHooks.closeMobileSidebar = closeMobileSidebar;
}

function initTuningDrawer() {
  const shell = $("app-shell");
  const drawer = $("tuning-drawer");
  const backdrop = $("drawer-backdrop");
  const toggleBtn = $("tuning-drawer-toggle");
  const closeBtn = $("tuning-drawer-close");
  let lastTrigger = null;

  const openDrawer = () => {
    if (!drawer) return;
    lastTrigger = document.activeElement;
    drawer.hidden = false;
    if (backdrop) backdrop.hidden = false;
    if (shell) shell.inert = true;
    toggleBtn?.setAttribute("aria-expanded", "true");
    closeBtn?.focus();
  };

  const closeDrawer = ({ restoreFocus = true } = {}) => {
    if (!drawer || drawer.hidden) return;
    drawer.hidden = true;
    if (backdrop) backdrop.hidden = true;
    if (shell) shell.inert = false;
    toggleBtn?.setAttribute("aria-expanded", "false");
    if (restoreFocus && lastTrigger instanceof HTMLElement) {
      lastTrigger.focus();
    }
  };

  uiHooks.openTuningDrawer = openDrawer;

  toggleBtn?.addEventListener("click", () => {
    if (drawer?.hidden) openDrawer();
    else closeDrawer();
  });
  closeBtn?.addEventListener("click", () => closeDrawer());
  backdrop?.addEventListener("click", () => closeDrawer());

  document.addEventListener("keydown", (ev) => {
    if (!drawer || drawer.hidden) return;
    if (ev.key === "Escape") {
      ev.preventDefault();
      closeDrawer();
    } else {
      trapTabKey(drawer, ev);
    }
  });
}

function initApiKeyDialog() {
  const toggle = $("apikey-toggle");
  const dialog = $("apikey-dialog");
  const input = $("apikey-input");
  input.value = api.getApiKey();

  const updateLabel = () => {
    const hasKey = Boolean(api.getApiKey());
    toggle.textContent = hasKey ? "Key *" : "Key";
    toggle.classList.toggle("pill-accent", hasKey);
  };
  updateLabel();

  const openDialog = () => {
    if (!dialog) return;
    input.value = api.getApiKey();
    if (!dialog.open) dialog.showModal();
    input.focus();
  };

  uiHooks.openApiKeyPopover = openDialog;

  toggle?.addEventListener("click", openDialog);
  $("apikey-dialog-close")?.addEventListener("click", () => dialog?.close());

  const saveKey = () => {
    api.setApiKey(input.value.trim());
    updateLabel();
    dialog?.close();
    showToast("Đã lưu API Key cho phiên hiện tại.");
    refreshServerState();
  };

  $("apikey-save")?.addEventListener("click", saveKey);
  input?.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      saveKey();
    }
  });

  $("apikey-clear")?.addEventListener("click", () => {
    input.value = "";
    api.setApiKey("");
    updateLabel();
    dialog?.close();
    showToast("Đã xóa API Key.");
    refreshServerState();
  });
}

function initTabs() {
  const tabs = Array.from(document.querySelectorAll('.sidebar-nav [role="tab"]'));

  const activate = (tab, { updateHash = true } = {}) => {
    if (!tab) return;
    const target = tab.dataset.tab;
    state.activeTab = target;

    for (const t of tabs) {
      const active = t === tab;
      t.setAttribute("aria-selected", String(active));
      t.tabIndex = active ? 0 : -1;
      $(`panel-${t.dataset.tab}`).hidden = !active;
    }

    const meta = TAB_META[target] || TAB_META.speech;
    document.title = meta.pageTitle;
    if ($("view-title")) $("view-title").textContent = meta.heading;
    if ($("view-sub")) $("view-sub").textContent = meta.sub;

    setSystemTabActive(target === "system");
    if (target === "system") {
      renderSystemSpecs();
    }
    if (updateHash && window.location.hash !== `#${target}`) {
      history.replaceState(null, "", `#${target}`);
    }
    uiHooks.closeMobileSidebar?.();
  };

  uiHooks.switchTab = (name) => {
    const tab = tabs.find((t) => t.dataset.tab === name);
    if (tab) activate(tab);
  };

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => activate(tab));
    tab.addEventListener("keydown", (ev) => {
      let nextIdx = null;
      if (ev.key === "ArrowDown" || ev.key === "ArrowRight") nextIdx = (index + 1) % tabs.length;
      else if (ev.key === "ArrowUp" || ev.key === "ArrowLeft") nextIdx = (index - 1 + tabs.length) % tabs.length;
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
      showToast("Không tự động sao chép được — hãy copy thủ công.", "warn");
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

  $("quick-inspect-btn")?.addEventListener("click", () => {
    const handler = uiHooks.inspectHandlers[state.activeTab] || uiHooks.inspectHandlers.speech;
    handler?.();
  });
}

function setHealthIcon(status) {
  const icon = $("health-icon");
  if (!icon) return;
  if (status === "ok") {
    icon.innerHTML = '<path d="M3.5 8.5l3 3 6-6.5" stroke-linecap="round" stroke-linejoin="round" />';
  } else if (status === "err") {
    icon.innerHTML = '<path d="M8 3.2L13.5 13H2.5L8 3.2z" stroke-linejoin="round" /><path d="M8 6.8v2.7M8 11.3h.01" stroke-linecap="round" />';
  } else {
    icon.innerHTML = '<circle cx="8" cy="8" r="5.5" />';
  }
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

    pill.className = "status-tile pill-ok";
    const loadedLabel = health.loaded ? "Ready" : "Idle";
    const srShort = `${Math.round((health.sample_rate || 48000) / 1000)}k`;
    const fullLabel = `Online (${loadedLabel}) · ${health.device} (${health.backend}) · ${health.sample_rate} Hz`;
    healthText.textContent = `${loadedLabel} · ${health.device} · ${srShort}`;
    pill.title = `${fullLabel} — Nhấn để làm mới`;
    pill.setAttribute("aria-label", fullLabel);
    setHealthIcon("ok");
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
    pill.className = "status-tile pill-err";
    healthText.textContent = "Offline";
    const errLabel = `Lỗi kết nối: ${err.message}`;
    pill.title = errLabel;
    pill.setAttribute("aria-label", errLabel);
    setHealthIcon("err");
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
  initSidebarShell();
  initTuningDrawer();
  initApiKeyDialog();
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
