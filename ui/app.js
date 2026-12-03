const state = {
  boot: { phase: "checking_gpu", has_cuda: null, device_name: "" },
  bootSkipped: false,
  is_running: false,
  queue: [],
  selected_id: null,
  batch_output_dir: "",
  last_output_exists: false,
  preview: { version: 0, has_original: false, has_colored: false, caption: "" },
  previewMode: "compare", // "compare" | "split"
  splitPct: 50,
  settings: {
    quality_size: 768,
    skip_completed: true,
    device: "auto",
    dpi: 150,
    denoise: true,
    denoise_sigma: 25,
    page_range: "",
    stitch_folder_pdf: false,
    output_format: "auto",
  },
};

const $ = (id) => document.getElementById(id);

let toastTimer = null;
function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 3500);
}

async function apiPost(path, body = null) {
  const opts = {
    method: "POST",
    headers: {},
  };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const resp = await fetch(path, opts);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || `Request failed (${resp.status})`);
  }
  return data;
}

async function uploadFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  showToast(`Adding ${files.length} file(s)...`);
  let totalAdded = 0;
  for (const file of files) {
    const resp = await fetch("/api/upload", {
      method: "POST",
      headers: { "X-Filename": encodeURIComponent(file.name) },
      body: file,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      showToast(data.error || `Could not add ${file.name}`);
      continue;
    }
    totalAdded += data.added || 0;
  }
  if (totalAdded > 0) {
    showToast(`Added ${totalAdded} file(s)`);
  }
}

function renderActiveView() {
  const bootDone = state.boot.phase === "ready" || state.bootSkipped;
  $("view-boot").classList.toggle("hidden", bootDone);
  $("app-header").classList.toggle("hidden", !bootDone);

  if (!bootDone) {
    $("view-empty").classList.add("hidden");
    $("view-studio").classList.add("hidden");
    return;
  }

  const hasItems = state.queue.length > 0;
  $("view-empty").classList.toggle("hidden", hasItems);
  $("view-studio").classList.toggle("hidden", !hasItems);
  if (hasItems) {
    requestAnimationFrame(sizeCompareStage);
  }
}

function renderBoot() {
  const b = state.boot;
  $("boot-step-gpu").dataset.state = b.gpu_status || "waiting";
  $("boot-gpu-label").textContent = b.gpu_label || "";
  $("boot-step-model").dataset.state = b.model_status || "waiting";
  $("boot-model-label").textContent = b.model_label || "";

  const errBox = $("boot-error-box");
  if (b.phase === "error" && b.error) {
    $("boot-error-text").textContent = b.error;
    errBox.classList.remove("hidden");
  } else {
    errBox.classList.add("hidden");
  }

  // Update header hardware pill
  const pill = $("hw-pill");
  const pillText = $("hw-pill-text");
  pill.className = "hw-pill";
  if (b.phase === "error") {
    pill.classList.add("hw-error");
    pillText.textContent = "Model load error";
  } else if (b.phase === "checking_gpu") {
    pill.classList.add("hw-checking");
    pillText.textContent = "Checking PC...";
  } else if (b.phase === "loading_model") {
    pill.classList.add("hw-checking");
    pillText.textContent = "Loading colorizer...";
  } else if (b.has_cuda) {
    pill.classList.add("hw-ready-gpu");
    pillText.textContent = `Fast Mode · ${b.device_name}`;
  } else {
    pill.classList.add("hw-ready-cpu");
    pillText.textContent = "Standard Mode (CPU)";
  }

  // Disable Run button until model is ready (unless GPU/model already loaded)
  const runBtn = $("btn-primary-run");
  if (runBtn) {
    const waitingModel = b.phase !== "ready" && b.phase !== "error";
    runBtn.disabled = state.is_running || waitingModel;
    updateRunButtonText();
  }

  renderActiveView();
}

function updateRunButtonText() {
  const btn = $("btn-primary-run");
  if (state.boot.phase !== "ready" && state.boot.phase !== "error") {
    btn.textContent = "Loading colorizer...";
    return;
  }
  const n = state.queue.length;
  btn.textContent = n > 1 ? `Colorize ${n} Files` : "Colorize Manga";
}

function fileIconSvg(mode) {
  if (mode === "folder") {
    return `<svg width="16" height="16" viewBox="0 0 24 24" fill="none"><path d="M3 7C3 5.89543 3.89543 5 5 5H9.5L11.5 7.5H19C20.1046 7.5 21 8.39543 21 9.5V17.5C21 18.6046 20.1046 19.5 19 19.5H5C3.89543 19.5 3 18.6046 3 17.5V7Z" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/></svg>`;
  }
  if (mode === "image") {
    return `<svg width="16" height="16" viewBox="0 0 24 24" fill="none"><rect x="3.5" y="4.5" width="17" height="15" rx="2.5" stroke="currentColor" stroke-width="1.7"/><circle cx="8.5" cy="9.5" r="1.4" fill="currentColor"/><path d="M20.5 16L16 11.5L9.5 18" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
  }
  if (mode === "cbz") {
    return `<svg width="16" height="16" viewBox="0 0 24 24" fill="none"><rect x="4" y="4" width="16" height="16" rx="2.5" stroke="currentColor" stroke-width="1.7"/><path d="M9 4V20M12 8.5H16M12 12H16" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>`;
  }
  return `<svg width="16" height="16" viewBox="0 0 24 24" fill="none"><path d="M14 3.5H7C5.89543 3.5 5 4.39543 5 5.5V18.5C5 19.6046 5.89543 20.5 7 20.5H17C18.1046 20.5 19 19.6046 19 18.5V8.5L14 3.5Z" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/><path d="M14 3.5V8.5H19" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/></svg>`;
}

function renderQueue() {
  const list = $("queue-list");
  list.innerHTML = "";
  const n = state.queue.length;
  $("queue-count").textContent = n === 1 ? "1 file" : `${n} files`;

  for (let i = 0; i < n; i++) {
    const item = state.queue[i];
    const li = document.createElement("li");
    li.className = "queue-item" + (item.id === state.selected_id ? " selected" : "");
    li.setAttribute("role", "option");
    li.setAttribute("aria-selected", item.id === state.selected_id ? "true" : "false");
    li.tabIndex = 0;

    li.innerHTML = `
      <span class="q-icon" aria-hidden="true">${fileIconSvg(item.input_mode)}</span>
      <div class="q-info">
        <div class="q-name"></div>
        <div class="q-sub"></div>
      </div>
      <div class="q-actions">
        <button class="q-action-btn" data-act="up" title="Move up" type="button" aria-label="Move up" ${state.is_running || i === 0 ? "disabled" : ""}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none"><path d="M18 15L12 9L6 15" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </button>
        <button class="q-action-btn" data-act="down" title="Move down" type="button" aria-label="Move down" ${state.is_running || i === n - 1 ? "disabled" : ""}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none"><path d="M6 9L12 15L18 9" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </button>
        <button class="q-action-btn" data-act="remove" title="Remove" type="button" aria-label="Remove" ${state.is_running ? "disabled" : ""}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none"><path d="M6 6L18 18M18 6L6 18" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
        </button>
      </div>
      <span class="q-status q-status-${item.status_kind || "ready"}"></span>
    `;

    li.querySelector(".q-name").textContent = item.name;
    li.querySelector(".q-name").title = item.input_path;
    li.querySelector(".q-sub").textContent = item.meta;
    li.querySelector(".q-status").textContent = item.status;

    li.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-act]");
      if (btn) {
        e.stopPropagation();
        const act = btn.dataset.act;
        if (act === "up") apiPost("/api/queue/move", { id: item.id, delta: -1 }).catch((err) => showToast(err.message));
        if (act === "down") apiPost("/api/queue/move", { id: item.id, delta: 1 }).catch((err) => showToast(err.message));
        if (act === "remove") apiPost("/api/queue/remove", { id: item.id }).catch((err) => showToast(err.message));
        return;
      }
      apiPost("/api/queue/select", { id: item.id }).catch((err) => showToast(err.message));
    });

    list.appendChild(li);
  }

  // Save-to label
  const saveEl = $("save-to-label");
  if (state.batch_output_dir) {
    const parts = state.batch_output_dir.split(/[\\/]/).filter(Boolean);
    saveEl.textContent = parts[parts.length - 1] || state.batch_output_dir;
    saveEl.title = state.batch_output_dir;
    $("btn-reset-outdir").classList.remove("hidden");
  } else {
    saveEl.textContent = "Same folder as original";
    saveEl.title = "Saved next to each original file";
    $("btn-reset-outdir").classList.add("hidden");
  }

  updateRunButtonText();
  renderActiveView();
}

function syncSettingsUI() {
  const s = state.settings;
  document.querySelectorAll("[data-quality]").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.quality) === Number(s.quality_size));
    btn.disabled = state.is_running;
  });
  $("chk-skip-empty").checked = !!s.skip_completed;
  $("chk-skip-studio").checked = !!s.skip_completed;
  $("chk-skip-empty").disabled = state.is_running;
  $("chk-skip-studio").disabled = state.is_running;

  $("set-device").value = s.device || "auto";
  $("set-dpi").value = String(s.dpi || 150);
  $("set-denoise").checked = !!s.denoise;
  $("set-sigma").value = String(s.denoise_sigma ?? 25);
  $("set-sigma-val").textContent = String(s.denoise_sigma ?? 25);
  $("set-sigma").disabled = !s.denoise || state.is_running;
  $("set-pages").value = s.page_range || "";
  $("set-output-format").value = s.output_format || "auto";
  $("set-stitch").checked = !!s.stitch_folder_pdf;

  ["set-device", "set-dpi", "set-denoise", "set-pages", "set-output-format", "set-stitch"].forEach((id) => {
    $(id).disabled = state.is_running;
  });

  // Running buttons
  $("btn-side-add-files").disabled = state.is_running;
  $("btn-side-add-folder").disabled = state.is_running;
  $("btn-side-clear").disabled = state.is_running;
  $("btn-change-outdir").disabled = state.is_running;
  $("btn-reset-outdir").disabled = state.is_running;

  $("btn-primary-run").classList.toggle("hidden", state.is_running);
  $("btn-primary-stop").classList.toggle("hidden", !state.is_running);
}

function sizeCompareStage() {
  const canvas = $("artboard-canvas");
  const stage = $("compare-stage");
  const img = $("img-orig");
  if (stage.classList.contains("hidden") || !img.naturalWidth || !img.naturalHeight) return;

  const availW = Math.max(120, canvas.clientWidth - 36);
  const availH = Math.max(120, canvas.clientHeight - 36);
  const ratio = img.naturalWidth / img.naturalHeight;

  let w = availW;
  let h = w / ratio;
  if (h > availH) {
    h = availH;
    w = h * ratio;
  }
  stage.style.width = `${Math.round(w)}px`;
  stage.style.height = `${Math.round(h)}px`;
}

function renderPreview() {
  const p = state.preview;
  $("preview-caption").textContent = p.caption || "Select a file to preview";
  const hasOrig = !!p.has_original;
  const hasColored = !!p.has_colored;

  $("view-mode-switch").classList.toggle("hidden", !(hasOrig && hasColored));
  $("artboard-empty").classList.toggle("hidden", hasOrig);

  if (!hasOrig) {
    $("compare-stage").classList.add("hidden");
    $("split-stage").classList.add("hidden");
    return;
  }

  const origUrl = `/api/preview/original?v=${p.version}`;
  const coloredUrl = `/api/preview/colored?v=${p.version}`;

  if (hasColored && state.previewMode === "split") {
    $("compare-stage").classList.add("hidden");
    $("split-stage").classList.remove("hidden");
    $("split-orig").src = origUrl;
    $("split-colored").src = coloredUrl;
    return;
  }

  $("split-stage").classList.add("hidden");
  $("compare-stage").classList.remove("hidden");

  const imgOrig = $("img-orig");
  const imgColored = $("img-colored");
  imgOrig.onload = () => sizeCompareStage();
  imgOrig.src = origUrl;

  if (hasColored) {
    imgColored.src = coloredUrl;
    imgColored.classList.remove("hidden");
    $("compare-divider").classList.remove("hidden");
    $("tag-orig").classList.remove("hidden");
    $("tag-colored").classList.remove("hidden");
  } else {
    imgColored.classList.add("hidden");
    $("compare-divider").classList.add("hidden");
    $("tag-orig").classList.add("hidden");
    $("tag-colored").classList.add("hidden");
  }

  requestAnimationFrame(sizeCompareStage);
}

function setSplit(pct) {
  state.splitPct = Math.max(0, Math.min(100, pct));
  $("compare-stage").style.setProperty("--split", `${state.splitPct}%`);
  $("compare-divider").setAttribute("aria-valuenow", String(Math.round(state.splitPct)));
}

function renderProgress(itemPct, itemLabel, batchPct, batchLabel) {
  $("status-text").textContent = itemLabel || "Ready.";
  const showItemBar = state.is_running;
  $("item-progress-bar").classList.toggle("hidden", !showItemBar);
  $("item-progress-fill").style.width = `${Math.max(0, Math.min(100, itemPct))}%`;

  const showBatch = state.is_running && state.queue.length > 1;
  $("batch-progress-row").classList.toggle("hidden", !showBatch);
  if (showBatch) {
    $("batch-progress-text").textContent = batchLabel || "";
    $("batch-progress-fill").style.width = `${Math.max(0, Math.min(100, batchPct))}%`;
  }

  $("result-actions").classList.toggle("hidden", state.is_running || !state.last_output_exists);
}

function applyFullState(snap) {
  state.boot = snap.boot || state.boot;
  state.is_running = !!snap.is_running;
  state.queue = snap.queue || [];
  state.selected_id = snap.selected_id || null;
  state.batch_output_dir = snap.batch_output_dir || "";
  state.last_output_exists = !!snap.last_output_exists;
  state.preview = snap.preview || state.preview;
  if (snap.settings) Object.assign(state.settings, snap.settings);

  renderBoot();
  renderQueue();
  syncSettingsUI();
  renderPreview();

  const bp = snap.batch_progress || {};
  const ip = snap.item_progress || {};
  renderProgress(ip.percent || 0, ip.label || "Ready.", bp.percent || 0, bp.label || "");
}

function connectEvents() {
  const es = new EventSource("/api/events");

  es.addEventListener("state", (e) => applyFullState(JSON.parse(e.data)));
  es.addEventListener("boot", (e) => {
    state.boot = JSON.parse(e.data);
    renderBoot();
  });
  es.addEventListener("queue", (e) => {
    const d = JSON.parse(e.data);
    state.queue = d.queue || [];
    state.selected_id = d.selected_id || null;
    state.batch_output_dir = d.batch_output_dir || "";
    renderQueue();
  });
  es.addEventListener("preview", (e) => {
    state.preview = JSON.parse(e.data);
    renderPreview();
  });
  es.addEventListener("progress", (e) => {
    const d = JSON.parse(e.data);
    renderProgress(d.item_percent, d.item_label, d.batch_percent, d.batch_label);
  });
  es.addEventListener("batch_start", (e) => {
    const d = JSON.parse(e.data);
    state.is_running = true;
    syncSettingsUI();
    renderProgress(0, "Starting...", d.percent, d.label);
  });
  es.addEventListener("batch_progress", (e) => {
    const d = JSON.parse(e.data);
    renderProgress(Number($("item-progress-fill").style.width.replace("%", "")) || 0, $("status-text").textContent, d.percent, d.label);
  });
  es.addEventListener("status", (e) => {
    const d = JSON.parse(e.data);
    $("status-text").textContent = d.message;
  });
  es.addEventListener("item_error", (e) => {
    const d = JSON.parse(e.data);
    showToast(`Failed on ${d.name}: ${d.message}`);
  });
  es.addEventListener("batch_done", (e) => {
    const d = JSON.parse(e.data);
    state.is_running = false;
    state.last_output_exists = !!d.last_output_exists;
    syncSettingsUI();
    renderQueue();
    renderProgress(100, d.summary, 100, d.summary);
  });
  es.addEventListener("batch_cancelled", (e) => {
    const d = JSON.parse(e.data);
    state.is_running = false;
    state.last_output_exists = !!d.last_output_exists;
    syncSettingsUI();
    renderQueue();
    renderProgress(0, d.summary, 0, d.summary);
  });
  es.addEventListener("error", (e) => {
    if (!e.data) return;
    const d = JSON.parse(e.data);
    state.is_running = false;
    syncSettingsUI();
    renderQueue();
    $("status-text").textContent = `Error: ${d.message}`;
    showToast(d.message);
  });
}

function openSettings() {
  $("drawer-backdrop").classList.remove("hidden");
  $("settings-drawer").classList.remove("hidden");
  $("btn-close-settings").focus();
}

function closeSettings() {
  $("drawer-backdrop").classList.add("hidden");
  $("settings-drawer").classList.add("hidden");
}

function setupListeners() {
  $("btn-skip-boot").addEventListener("click", () => {
    state.bootSkipped = true;
    renderActiveView();
  });
  $("btn-boot-retry").addEventListener("click", () => {
    apiPost("/api/boot/retry").catch((err) => showToast(err.message));
  });

  const pickFiles = async () => {
    try {
      const res = await apiPost("/api/pick-files");
      if (res.errors && res.errors.length) showToast(res.errors[0]);
    } catch (err) {
      showToast(err.message);
    }
  };
  const pickFolder = async () => {
    try {
      const res = await apiPost("/api/pick-folder");
      if (res.message) showToast(res.message);
    } catch (err) {
      showToast(err.message);
    }
  };

  $("btn-empty-add-files").addEventListener("click", pickFiles);
  $("btn-empty-add-folder").addEventListener("click", pickFolder);
  $("btn-side-add-files").addEventListener("click", pickFiles);
  $("btn-side-add-folder").addEventListener("click", pickFolder);
  $("btn-side-clear").addEventListener("click", () => {
    apiPost("/api/queue/clear").catch((err) => showToast(err.message));
  });

  $("btn-change-outdir").addEventListener("click", () => {
    apiPost("/api/pick-output-dir").catch((err) => showToast(err.message));
  });
  $("btn-reset-outdir").addEventListener("click", () => {
    apiPost("/api/output-dir", { dir: "" }).catch((err) => showToast(err.message));
  });

  document.querySelectorAll("[data-quality]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.settings.quality_size = Number(btn.dataset.quality);
      syncSettingsUI();
    });
  });

  const syncSkip = (val) => {
    state.settings.skip_completed = val;
    syncSettingsUI();
  };
  $("chk-skip-empty").addEventListener("change", (e) => syncSkip(e.target.checked));
  $("chk-skip-studio").addEventListener("change", (e) => syncSkip(e.target.checked));

  // Drawer controls
  $("btn-open-settings").addEventListener("click", openSettings);
  $("btn-close-settings").addEventListener("click", closeSettings);
  $("drawer-backdrop").addEventListener("click", closeSettings);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeSettings();
  });

  $("set-device").addEventListener("change", (e) => { state.settings.device = e.target.value; });
  $("set-dpi").addEventListener("change", (e) => { state.settings.dpi = Number(e.target.value); });
  $("set-denoise").addEventListener("change", (e) => {
    state.settings.denoise = e.target.checked;
    syncSettingsUI();
  });
  $("set-sigma").addEventListener("input", (e) => {
    state.settings.denoise_sigma = Number(e.target.value);
    $("set-sigma-val").textContent = e.target.value;
  });
  $("set-pages").addEventListener("input", (e) => { state.settings.page_range = e.target.value; });
  $("set-output-format").addEventListener("change", (e) => {
    state.settings.output_format = e.target.value;
    apiPost("/api/output-format", { output_format: e.target.value }).catch((err) => showToast(err.message));
  });
  $("set-stitch").addEventListener("change", (e) => { state.settings.stitch_folder_pdf = e.target.checked; });

  // Run & Stop
  $("btn-primary-run").addEventListener("click", () => {
    state.last_output_exists = false;
    apiPost("/api/start", { settings: state.settings }).catch((err) => showToast(err.message));
  });
  $("btn-primary-stop").addEventListener("click", () => {
    apiPost("/api/stop").catch((err) => showToast(err.message));
  });

  $("btn-open-result").addEventListener("click", () => {
    apiPost("/api/open-output").catch((err) => showToast(err.message));
  });
  $("btn-show-folder").addEventListener("click", () => {
    apiPost("/api/show-folder").catch((err) => showToast(err.message));
  });

  // Preview mode toggle
  document.querySelectorAll("[data-preview-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.previewMode = btn.dataset.previewMode;
      document.querySelectorAll("[data-preview-mode]").forEach((b) =>
        b.classList.toggle("active", b.dataset.previewMode === state.previewMode)
      );
      renderPreview();
    });
  });

  // Interactive Compare Slider
  const divider = $("compare-divider");
  const stage = $("compare-stage");
  let dragging = false;
  const updateFromPointer = (clientX) => {
    const rect = stage.getBoundingClientRect();
    if (rect.width <= 0) return;
    setSplit(((clientX - rect.left) / rect.width) * 100);
  };
  divider.addEventListener("pointerdown", (e) => {
    dragging = true;
    divider.setPointerCapture(e.pointerId);
    updateFromPointer(e.clientX);
  });
  divider.addEventListener("pointermove", (e) => {
    if (dragging) updateFromPointer(e.clientX);
  });
  divider.addEventListener("pointerup", () => { dragging = false; });
  divider.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") setSplit(state.splitPct - 4);
    if (e.key === "ArrowRight") setSplit(state.splitPct + 4);
  });

  window.addEventListener("resize", sizeCompareStage);

  // Drag-and-drop file upload
  let dragDepth = 0;
  window.addEventListener("dragenter", (e) => {
    e.preventDefault();
    dragDepth += 1;
    $("global-drop-overlay").classList.remove("hidden");
    $("drop-zone").classList.add("drag-over");
  });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("dragleave", (e) => {
    e.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      $("global-drop-overlay").classList.add("hidden");
      $("drop-zone").classList.remove("drag-over");
    }
  });
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    $("global-drop-overlay").classList.add("hidden");
    $("drop-zone").classList.remove("drag-over");
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
      uploadFiles(e.dataTransfer.files);
    }
  });

  window.addEventListener("beforeunload", () => {
    if (navigator.sendBeacon) {
      navigator.sendBeacon("/api/shutdown", "");
    }
  });
}

setupListeners();
connectEvents();
