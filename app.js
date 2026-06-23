/* ==========================================================================
   CHERRY AIR DRAW — Application Logic
   100% client-side. No servers, no databases, no API keys.

   Pipeline:
   webcam (getUserMedia) -> MediaPipe HandLandmarker (Tasks-Vision, WebGL/WASM)
   -> per-frame landmark math (pinch / open-palm / depth) -> Canvas2D drawing
   engine (vector stroke history, undo/redo, neon glow, transparent PNG export)
   ========================================================================== */

import {
  HandLandmarker,
  FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/vision_bundle.mjs";

/* ============================================================
   CONFIG — CDN model assets
   ============================================================ */
const WASM_BASE_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

/* ============================================================
   CONFIG — Tunable gesture / rendering constants
   ============================================================ */
const PINCH_ENTER_RATIO        = 0.32;   // pinch distance / hand-span below this => pinching
const PINCH_EXIT_RATIO         = 0.45;   // must exceed this to release (hysteresis avoids jitter)
const MODE_TOGGLE_DEBOUNCE_MS  = 350;    // minimum time between pinch-triggered mode toggles

const SPAN_FAR_PX              = 70;     // hand-span (wrist→middle-MCP) in capture pixels when far away
const SPAN_NEAR_PX             = 260;    // hand-span in capture pixels when close to camera
const MIN_BRUSH_PX             = 3;
const MAX_BRUSH_PX             = 42;

const SWIPE_WINDOW_MS          = 350;    // sliding window used to measure swipe velocity
const SWIPE_VELOCITY_THRESHOLD = 0.9;    // screen px / ms (~900 px/s) to register a swipe
const SWIPE_COOLDOWN_MS        = 800;    // lockout after a swipe fires

const STILL_THRESHOLD_PX       = 22;     // max drift allowed while "holding" an open palm
const HOLD_DURATION_MS         = 2000;   // open-palm hold time required to clear the canvas

const SELECT_HOLD_MS           = 1000;   // hover time required to air-select a palette color

const EXPORT_SCALE             = 2;      // multiplier applied when exporting a high-res PNG
const MAX_HISTORY_STATES       = 60;     // capped undo/redo depth (bounded memory use)
const MAX_DPR                  = 2.5;    // cap device-pixel-ratio so 4GB-VRAM GPUs stay smooth

/* ============================================================
   DOM REFERENCES
   ============================================================ */
const bootOverlay      = document.getElementById("bootOverlay");
const bootStatus       = document.getElementById("bootStatus");
const bootBarFill      = document.getElementById("bootBarFill");
const bootRetryBtn     = document.getElementById("bootRetryBtn");

const sidebar           = document.getElementById("sidebar");
const sidebarToggleBtn  = document.getElementById("sidebarToggleBtn");

const gpuToggle         = document.getElementById("gpuToggle");
const glowToggle        = document.getElementById("glowToggle");
const cameraVisToggle   = document.getElementById("cameraVisToggle");
const reticleToggle     = document.getElementById("reticleToggle");

const engineStatusBox   = document.getElementById("engineStatusBox");
const engineStatusText  = document.getElementById("engineStatusText");
const engineChipText    = document.getElementById("engineChipText");

const fpsValue          = document.getElementById("fpsValue");
const handStatusDot     = document.getElementById("handStatusDot");
const handStatusText    = document.getElementById("handStatusText");

const helpToggleBtn     = document.getElementById("helpToggleBtn");
const helpOverlay       = document.getElementById("helpOverlay");
const helpCloseBtn      = document.getElementById("helpCloseBtn");
const fullscreenBtn     = document.getElementById("fullscreenBtn");

const activeColorPreview = document.getElementById("activeColorPreview");
const activeColorHex     = document.getElementById("activeColorHex");
const activeSizeValue    = document.getElementById("activeSizeValue");
const activeModeValue    = document.getElementById("activeModeValue");
const sizeBarFill        = document.getElementById("sizeBarFill");

const undoBtn       = document.getElementById("undoBtn");
const redoBtn        = document.getElementById("redoBtn");
const clearBtn       = document.getElementById("clearBtn");
const snapshotBtn    = document.getElementById("snapshotBtn");

const paletteDock    = document.getElementById("paletteDock");
const opticalStage   = document.getElementById("opticalStage");
const video          = document.getElementById("webcam");
const drawCanvas     = document.getElementById("drawCanvas");
const fxCanvas       = document.getElementById("fxCanvas");
const toastHost      = document.getElementById("toastHost");

const holdProgressWrap   = document.getElementById("holdProgressWrap");
const holdProgressCircle = document.getElementById("holdProgressCircle");

const qbUndo        = document.getElementById("qbUndo");
const qbModeToggle   = document.getElementById("qbModeToggle");
const qbModeIcon     = document.getElementById("qbModeIcon");
const qbSnapshot     = document.getElementById("qbSnapshot");

const drawCtx = drawCanvas.getContext("2d");
const fxCtx   = fxCanvas.getContext("2d");

/* ============================================================
   MUTABLE STATE
   ============================================================ */
let handLandmarker   = null;
let modelSwitching   = false;
let gpuEnabled       = gpuToggle.checked;
let glowEnabled      = glowToggle.checked;
let reticleEnabled   = reticleToggle.checked;

let mode             = "hover";     // "draw" | "hover"
let currentColor     = "#00F0FF";   // hex string, or the sentinel "ERASER"
let currentSize      = 6;           // live dynamic brush diameter in CSS px

let stageSize        = { w: 0, h: 0 };

let activeStroke     = null;        // in-progress stroke object while mode === "draw"
let historyStates    = [[]];        // array of committed stroke-array snapshots
let historyIndex     = 0;

let prevPinchState   = false;
let pinchState        = false;
let lastModeToggleAt  = 0;

let palmHistory       = [];
let lastSwipeAt        = 0;
let holdStartTime      = null;
let holdAnchor          = null;

let lastVideoTime     = -1;
let lastFrameTime     = 0;

let fpsFrameTimes     = [];
let lastFpsUiUpdate    = 0;

let paletteDockRectCache = null;
let swatchRectsCache      = [];
let swatchHoverTimes      = new Map();

/* ============================================================
   SMALL UTILITIES
   ============================================================ */
function clampNum(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }

function mapRange(v, inMin, inMax, outMin, outMax) {
  const t = clampNum((v - inMin) / (inMax - inMin), 0, 1);
  return outMin + t * (outMax - outMin);
}

function dist2DRaw(a, b, vw, vh) {
  const dx = (a.x - b.x) * vw;
  const dy = (a.y - b.y) * vh;
  return Math.hypot(dx, dy);
}

function isFingerExtendedRaw(lm, tipIdx, pipIdx, wristIdx, vw, vh) {
  const dTip = dist2DRaw(lm[tipIdx], lm[wristIdx], vw, vh);
  const dPip = dist2DRaw(lm[pipIdx], lm[wristIdx], vw, vh);
  return dTip > dPip * 1.12;
}

function createToast(message, icon = "circle-check") {
  const el = document.createElement("div");
  el.className = "toast";
  el.innerHTML = `<i class="fa-solid fa-${icon}"></i><span>${message}</span>`;
  toastHost.appendChild(el);
  setTimeout(() => el.remove(), 1900);
}

/* ============================================================
   COORDINATE MAPPING
   The optical stage (video + canvases) is mirrored as a whole via
   CSS `transform: scaleX(-1)`. By drawing using the RAW (unmirrored)
   cover-fit mapping below, the visual result automatically lines up
   with the mirrored, selfie-style video underneath — no manual flip
   math required for anything that lives inside #opticalStage.
   ============================================================ */
function mapLandmarkToStageLocal(landmark) {
  const vw = video.videoWidth || 1280;
  const vh = video.videoHeight || 720;
  const videoAspect = vw / vh;
  const stageAspect = stageSize.w / stageSize.h;

  let scale, offsetX = 0, offsetY = 0;
  if (videoAspect > stageAspect) {
    // video is relatively wider than the stage -> height fills, width overflows
    scale = stageSize.h / vh;
    offsetX = (vw * scale - stageSize.w) / 2;
  } else {
    // video is relatively taller than the stage -> width fills, height overflows
    scale = stageSize.w / vw;
    offsetY = (vh * scale - stageSize.h) / 2;
  }

  return {
    x: landmark.x * vw * scale - offsetX,
    y: landmark.y * vh * scale - offsetY
  };
}

/* Converts a stage-local (unmirrored) point into real viewport screen-space,
   which is what DOM elements like the palette swatches actually occupy. */
function stageLocalToViewport(localX, localY) {
  const rect = opticalStage.getBoundingClientRect();
  return {
    x: rect.left + (stageSize.w - localX), // mirrored horizontally
    y: rect.top + localY
  };
}

/* ============================================================
   CANVAS RESIZE
   ============================================================ */
function resizeCanvases() {
  const rect = opticalStage.getBoundingClientRect();
  stageSize = { w: Math.max(rect.width, 1), h: Math.max(rect.height, 1) };
  const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);

  [drawCanvas, fxCanvas].forEach((cv) => {
    cv.width = Math.round(stageSize.w * dpr);
    cv.height = Math.round(stageSize.h * dpr);
    cv.style.width = stageSize.w + "px";
    cv.style.height = stageSize.h + "px";
  });

  drawCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  fxCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

  redrawAll();
  cacheSwatchRects();
}

const stageResizeObserver = new ResizeObserver(() => resizeCanvases());
stageResizeObserver.observe(opticalStage);
window.addEventListener("resize", () => {
  cacheSwatchRects();
  if (window.innerWidth > 880) sidebar.classList.remove("open");
});

/* ============================================================
   STROKE RENDERING PRIMITIVES
   Strokes are stored as normalized vector point lists so they
   replay correctly at any canvas resolution (undo/redo, window
   resize, and the high-res snapshot export all share this path).
   ============================================================ */
function drawSegment(ctx, p0, p1, p2, color, size, glow) {
  const midA = { x: (p0.x + p1.x) / 2, y: (p0.y + p1.y) / 2 };
  const midB = { x: (p1.x + p2.x) / 2, y: (p1.y + p2.y) / 2 };

  ctx.beginPath();
  ctx.moveTo(midA.x, midA.y);
  ctx.quadraticCurveTo(p1.x, p1.y, midB.x, midB.y);

  if (color === "ERASER") {
    ctx.globalCompositeOperation = "destination-out";
    ctx.strokeStyle = "rgba(0,0,0,1)";
    ctx.shadowBlur = 0;
  } else {
    ctx.globalCompositeOperation = "source-over";
    ctx.strokeStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = glow ? Math.max(8, size * 1.6) : 0;
  }
  ctx.lineWidth = Math.max(0.6, size);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.stroke();
  ctx.globalCompositeOperation = "source-over";
  ctx.shadowBlur = 0;
}

function stampDot(ctx, p, color, size, glow) {
  ctx.beginPath();
  ctx.arc(p.x, p.y, Math.max(0.4, size / 2), 0, Math.PI * 2);
  if (color === "ERASER") {
    ctx.globalCompositeOperation = "destination-out";
    ctx.fillStyle = "rgba(0,0,0,1)";
    ctx.shadowBlur = 0;
  } else {
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = glow ? Math.max(8, size * 1.6) : 0;
  }
  ctx.fill();
  ctx.globalCompositeOperation = "source-over";
  ctx.shadowBlur = 0;
}

/* Replays an entire committed stroke from scratch onto a target context
   at an arbitrary target resolution (w, h) — used by redraws and export. */
function renderStroke(ctx, stroke, w, h) {
  const minDim = Math.max(Math.min(w, h), 1);
  const abs = stroke.points.map((p) => ({
    x: p.nx * w,
    y: p.ny * h,
    size: p.ns * minDim
  }));
  if (abs.length === 0) return;

  stampDot(ctx, abs[0], stroke.color, abs[0].size, stroke.glow);
  if (abs.length >= 2) {
    drawSegment(ctx, abs[0], abs[0], abs[1], stroke.color, abs[1].size, stroke.glow);
  }
  for (let i = 2; i < abs.length; i++) {
    drawSegment(ctx, abs[i - 2], abs[i - 1], abs[i], stroke.color, abs[i].size, stroke.glow);
  }
}

function redrawAll() {
  drawCtx.clearRect(0, 0, stageSize.w, stageSize.h);
  const strokes = historyStates[historyIndex];
  for (const stroke of strokes) renderStroke(drawCtx, stroke, stageSize.w, stageSize.h);
}

/* ============================================================
   LIVE STROKE CAPTURE (incremental — draws only the newest segment)
   ============================================================ */
function beginStroke(pointStageLocal, size) {
  activeStroke = { color: currentColor, glow: glowEnabled, points: [], liveAbs: [] };
  addStrokePoint(pointStageLocal, size);
}

function addStrokePoint(pointStageLocal, size) {
  const minDim = Math.max(Math.min(stageSize.w, stageSize.h), 1);
  activeStroke.points.push({
    nx: pointStageLocal.x / stageSize.w,
    ny: pointStageLocal.y / stageSize.h,
    ns: size / minDim
  });
  activeStroke.liveAbs.push({ x: pointStageLocal.x, y: pointStageLocal.y, size });

  const n = activeStroke.liveAbs.length;
  if (n === 1) {
    stampDot(drawCtx, activeStroke.liveAbs[0], activeStroke.color, size, activeStroke.glow);
  } else if (n === 2) {
    const [p0, p1] = activeStroke.liveAbs;
    drawSegment(drawCtx, p0, p0, p1, activeStroke.color, p1.size, activeStroke.glow);
  } else {
    const p0 = activeStroke.liveAbs[n - 3];
    const p1 = activeStroke.liveAbs[n - 2];
    const p2 = activeStroke.liveAbs[n - 1];
    drawSegment(drawCtx, p0, p1, p2, activeStroke.color, p2.size, activeStroke.glow);
  }
}

function endStroke() {
  if (!activeStroke) return;
  if (activeStroke.points.length > 0) historyPush(activeStroke);
  activeStroke = null;
}

/* ============================================================
   HISTORY (UNDO / REDO / CLEAR)
   ============================================================ */
function historyPush(stroke) {
  const newState = historyStates[historyIndex].concat([stroke]);
  historyStates = historyStates.slice(0, historyIndex + 1);
  historyStates.push(newState);
  historyIndex++;
  if (historyStates.length > MAX_HISTORY_STATES) {
    historyStates.shift();
    historyIndex--;
  }
  updateUndoRedoButtons();
}

function performUndo() {
  if (historyIndex <= 0) return;
  historyIndex--;
  redrawAll();
  updateUndoRedoButtons();
  createToast("Undo", "rotate-left");
}

function performRedo() {
  if (historyIndex >= historyStates.length - 1) return;
  historyIndex++;
  redrawAll();
  updateUndoRedoButtons();
  createToast("Redo", "rotate-right");
}

function performClear() {
  if (historyStates[historyIndex].length === 0) {
    createToast("Canvas already empty", "circle-info");
    return;
  }
  historyStates = historyStates.slice(0, historyIndex + 1);
  historyStates.push([]);
  historyIndex++;
  redrawAll();
  updateUndoRedoButtons();
  createToast("Canvas cleared", "trash-can");
}

function updateUndoRedoButtons() {
  const canUndo = historyIndex > 0;
  const canRedo = historyIndex < historyStates.length - 1;
  undoBtn.disabled = !canUndo;
  redoBtn.disabled = !canRedo;
  qbUndo.disabled = !canUndo;
}

/* ============================================================
   HIGH-RES TRANSPARENT PNG EXPORT
   ============================================================ */
function performSnapshot() {
  const w = Math.round(stageSize.w * EXPORT_SCALE);
  const h = Math.round(stageSize.h * EXPORT_SCALE);
  const off = document.createElement("canvas");
  off.width = w;
  off.height = h;
  const offCtx = off.getContext("2d");
  offCtx.clearRect(0, 0, w, h);

  const strokes = historyStates[historyIndex];
  for (const stroke of strokes) renderStroke(offCtx, stroke, w, h);

  off.toBlob((blob) => {
    if (!blob) { createToast("Export failed", "triangle-exclamation"); return; }
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const stamp = new Date().toISOString().replace(/[:.]/g, "-");
    a.href = url;
    a.download = `cherryair-draw-${stamp}.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }, "image/png");

  createToast("High-res PNG saved", "download");
}

/* ============================================================
   PALETTE — air-selection zones at the top of the stage
   ============================================================ */
function cacheSwatchRects() {
  paletteDockRectCache = paletteDock.getBoundingClientRect();
  swatchRectsCache = Array.from(paletteDock.querySelectorAll(".swatch")).map((el) => ({
    el,
    rect: el.getBoundingClientRect(),
    progressEl: el.querySelector(".swatch-progress")
  }));
}

function isPointOverPalette(x, y) {
  if (!paletteDockRectCache) return false;
  const r = paletteDockRectCache;
  const pad = 16;
  return x >= r.left - pad && x <= r.right + pad && y >= r.top - pad && y <= r.bottom + pad;
}

function resetSwatchHover() {
  for (const { progressEl } of swatchRectsCache) {
    progressEl.style.setProperty("--show", 0);
    progressEl.style.setProperty("--p", 0);
  }
  swatchHoverTimes = new Map();
}

function updatePaletteHover(viewportX, viewportY, overPalette, dtMs) {
  for (const entry of swatchRectsCache) {
    const { el, rect, progressEl } = entry;
    const cx = (rect.left + rect.right) / 2;
    const cy = (rect.top + rect.bottom) / 2;
    const r = rect.width / 2 + 6;
    const inside = overPalette && Math.hypot(viewportX - cx, viewportY - cy) <= r;

    if (inside) {
      const t = (swatchHoverTimes.get(el) || 0) + dtMs;
      swatchHoverTimes.set(el, t);
      const pct = clampNum((t / SELECT_HOLD_MS) * 100, 0, 100);
      progressEl.style.setProperty("--p", pct.toFixed(1));
      progressEl.style.setProperty("--show", 1);
      if (t >= SELECT_HOLD_MS) {
        selectColor(el.dataset.color);
        resetSwatchHover();
        return;
      }
    } else {
      swatchHoverTimes.set(el, 0);
      progressEl.style.setProperty("--show", 0);
    }
  }
}

function selectColor(value) {
  currentColor = value;
  paletteDock.querySelectorAll(".swatch").forEach((el) => {
    el.classList.toggle("active", el.dataset.color === value);
  });
  updateBrushReadoutUI();
  createToast(value === "ERASER" ? "Eraser selected" : "Color selected", "palette");
}

paletteDock.querySelectorAll(".swatch").forEach((el) => {
  el.addEventListener("click", () => selectColor(el.dataset.color));
});

/* ============================================================
   BRUSH / MODE UI READOUTS
   ============================================================ */
function updateBrushReadoutUI() {
  if (currentColor === "ERASER") {
    activeColorPreview.style.background =
      "repeating-linear-gradient(45deg,#1a2030,#1a2030 6px,#2a3147 6px,#2a3147 12px)";
    activeColorPreview.style.boxShadow = "0 0 10px rgba(255,255,255,0.15)";
    activeColorHex.textContent = "ERASER";
  } else {
    activeColorPreview.style.background = currentColor;
    activeColorPreview.style.boxShadow =
      `0 0 18px 2px ${currentColor}, inset 0 0 8px rgba(255,255,255,0.4)`;
    activeColorHex.textContent = currentColor.toUpperCase();
  }
  activeSizeValue.textContent = Math.round(currentSize) + " px";
  sizeBarFill.style.width = mapRange(currentSize, MIN_BRUSH_PX, MAX_BRUSH_PX, 6, 100) + "%";
}

function updateModeUI() {
  activeModeValue.textContent = mode.toUpperCase();
  qbModeIcon.className = mode === "draw" ? "fa-solid fa-pen" : "fa-solid fa-arrow-pointer";
  qbModeToggle.classList.toggle("mode-draw", mode === "draw");
}

function toggleMode() {
  mode = mode === "draw" ? "hover" : "draw";
  updateModeUI();
  createToast(mode === "draw" ? "Draw mode" : "Hover mode", mode === "draw" ? "pen" : "arrow-pointer");
}

function setHandDetected(detected) {
  handStatusDot.classList.toggle("live", detected);
  handStatusText.textContent = detected ? "TRACKING" : "NO HAND";
}

function currentColorForUI() {
  return currentColor === "ERASER" ? "#cfd6e6" : currentColor;
}

/* ============================================================
   HOLD-TO-CLEAR PROGRESS HUD
   ============================================================ */
const HOLD_CIRCUMFERENCE = 2 * Math.PI * 27;
holdProgressCircle.style.strokeDasharray = String(HOLD_CIRCUMFERENCE);
holdProgressCircle.style.strokeDashoffset = String(HOLD_CIRCUMFERENCE);

function setHoldProgressVisible(visible) {
  holdProgressWrap.classList.toggle("hidden", !visible);
}
function setHoldProgress(t) {
  holdProgressCircle.style.strokeDashoffset = String(HOLD_CIRCUMFERENCE * (1 - clampNum(t, 0, 1)));
}

/* ============================================================
   REAL-TIME HUD RETICLE (drawn on the fx canvas every frame)
   ============================================================ */
function renderReticle(point, currentMode, overPalette) {
  if (!reticleEnabled) return;
  const color = overPalette ? "#FFD93D" : (currentMode === "draw" ? currentColorForUI() : "#8590ab");

  fxCtx.save();
  fxCtx.translate(point.x, point.y);
  fxCtx.strokeStyle = color;
  fxCtx.fillStyle = color;
  fxCtx.lineWidth = 1.5;
  fxCtx.shadowColor = color;
  fxCtx.shadowBlur = 10;

  if (currentMode === "draw" && !overPalette) {
    fxCtx.globalAlpha = 0.85;
    fxCtx.beginPath();
    fxCtx.arc(0, 0, Math.max(currentSize / 2, 4), 0, Math.PI * 2);
    fxCtx.fill();
    fxCtx.globalAlpha = 1;
  }

  fxCtx.beginPath();
  fxCtx.arc(0, 0, 16, 0, Math.PI * 2);
  fxCtx.stroke();

  fxCtx.beginPath();
  fxCtx.moveTo(0, -24); fxCtx.lineTo(0, -16);
  fxCtx.moveTo(0, 24);  fxCtx.lineTo(0, 16);
  fxCtx.moveTo(-24, 0); fxCtx.lineTo(-16, 0);
  fxCtx.moveTo(24, 0);  fxCtx.lineTo(16, 0);
  fxCtx.stroke();

  fxCtx.restore();
}

/* ============================================================
   GESTURE: SWIPE (UNDO/REDO) + HOLD-STILL (CLEAR)
   Evaluated only while an open palm is detected.
   ============================================================ */
function handlePalmGestures(openPalm, palmPointStageLocal, nowMs) {
  if (!openPalm) {
    holdStartTime = null;
    setHoldProgressVisible(false);
    palmHistory = [];
    return;
  }

  palmHistory.push({ x: palmPointStageLocal.x, t: nowMs });
  while (palmHistory.length && nowMs - palmHistory[0].t > SWIPE_WINDOW_MS) palmHistory.shift();

  if (palmHistory.length >= 2) {
    const oldest = palmHistory[0];
    const newest = palmHistory[palmHistory.length - 1];
    const dt = newest.t - oldest.t;
    if (dt > 30) {
      const localVelocity = (newest.x - oldest.x) / dt;   // px/ms in stage-local space
      const screenVelocity = -localVelocity;               // mirrored -> flip sign for on-screen direction
      if (Math.abs(screenVelocity) > SWIPE_VELOCITY_THRESHOLD && (nowMs - lastSwipeAt) > SWIPE_COOLDOWN_MS) {
        lastSwipeAt = nowMs;
        palmHistory = [];
        holdStartTime = null;
        setHoldProgressVisible(false);
        if (screenVelocity < 0) performUndo();
        else performRedo();
        return;
      }
    }
  }

  if (holdStartTime === null) {
    holdStartTime = nowMs;
    holdAnchor = palmPointStageLocal;
  } else {
    const moved = Math.hypot(palmPointStageLocal.x - holdAnchor.x, palmPointStageLocal.y - holdAnchor.y);
    if (moved > STILL_THRESHOLD_PX) {
      holdStartTime = nowMs;
      holdAnchor = palmPointStageLocal;
    }
  }

  const elapsed = nowMs - holdStartTime;
  if (elapsed > 150) {
    setHoldProgressVisible(true);
    setHoldProgress(elapsed / HOLD_DURATION_MS);
  }
  if (elapsed >= HOLD_DURATION_MS) {
    performClear();
    holdStartTime = null;
    setHoldProgressVisible(false);
  }
}

/* ============================================================
   PER-FRAME RESULT HANDLER
   ============================================================ */
function handleNoHand() {
  if (activeStroke) endStroke();
  setHandDetected(false);
  holdStartTime = null;
  setHoldProgressVisible(false);
  resetSwatchHover();
  palmHistory = [];
}

function handleResults(result, nowMs, dtMs) {
  const list = result.landmarks;
  if (!list || list.length === 0) {
    handleNoHand();
    return;
  }
  setHandDetected(true);
  const lm = list[0];
  const vw = video.videoWidth || 1280;
  const vh = video.videoHeight || 720;

  const indexTip = mapLandmarkToStageLocal(lm[8]);
  const palmPt = mapLandmarkToStageLocal(lm[9]);

  const handSpanPx = dist2DRaw(lm[0], lm[9], vw, vh);
  const pinchPx = dist2DRaw(lm[4], lm[8], vw, vh);
  const pinchRatio = pinchPx / Math.max(handSpanPx, 1);

  if (!pinchState && pinchRatio < PINCH_ENTER_RATIO) pinchState = true;
  else if (pinchState && pinchRatio > PINCH_EXIT_RATIO) pinchState = false;

  currentSize = clampNum(
    mapRange(handSpanPx, SPAN_FAR_PX, SPAN_NEAR_PX, MIN_BRUSH_PX, MAX_BRUSH_PX),
    MIN_BRUSH_PX, MAX_BRUSH_PX
  );
  updateBrushReadoutUI();

  const extendedCount =
    (isFingerExtendedRaw(lm, 8, 6, 0, vw, vh) ? 1 : 0) +
    (isFingerExtendedRaw(lm, 12, 10, 0, vw, vh) ? 1 : 0) +
    (isFingerExtendedRaw(lm, 16, 14, 0, vw, vh) ? 1 : 0) +
    (isFingerExtendedRaw(lm, 20, 18, 0, vw, vh) ? 1 : 0);
  const openPalm = extendedCount >= 3 && !pinchState;

  const viewportPt = stageLocalToViewport(indexTip.x, indexTip.y);
  const overPalette = isPointOverPalette(viewportPt.x, viewportPt.y);

  if (pinchState && !prevPinchState && (nowMs - lastModeToggleAt > MODE_TOGGLE_DEBOUNCE_MS) && !overPalette) {
    toggleMode();
    lastModeToggleAt = nowMs;
    if (activeStroke) endStroke();
  }
  prevPinchState = pinchState;

  updatePaletteHover(viewportPt.x, viewportPt.y, overPalette, dtMs);

  const shouldDraw = mode === "draw" && !openPalm && !overPalette && !pinchState;
  if (shouldDraw) {
    if (!activeStroke) beginStroke(indexTip, currentSize);
    else addStrokePoint(indexTip, currentSize);
  } else if (activeStroke) {
    endStroke();
  }

  handlePalmGestures(openPalm, palmPt, nowMs);
  renderReticle(indexTip, mode, overPalette);
}

/* ============================================================
   MAIN RENDER / DETECTION LOOP
   ============================================================ */
function computeFps(nowMs) {
  fpsFrameTimes.push(nowMs);
  while (fpsFrameTimes.length && nowMs - fpsFrameTimes[0] > 1000) fpsFrameTimes.shift();
  if (nowMs - lastFpsUiUpdate > 250) {
    fpsValue.textContent = String(fpsFrameTimes.length);
    lastFpsUiUpdate = nowMs;
  }
}

function tick() {
  requestAnimationFrame(tick);
  const nowMs = performance.now();
  computeFps(nowMs);

  fxCtx.clearRect(0, 0, stageSize.w, stageSize.h);

  if (handLandmarker && !modelSwitching && video.readyState >= 2 && nowMs !== lastVideoTime) {
    const dtMs = lastFrameTime ? (nowMs - lastFrameTime) : 16.7;
    lastFrameTime = nowMs;
    lastVideoTime = nowMs;
    const result = handLandmarker.detectForVideo(video, nowMs);
    handleResults(result, nowMs, dtMs);
  }
}

/* ============================================================
   ENGINE — GPU / CPU DELEGATE (RTX 3050 acceleration toggle)
   ============================================================ */
function updateEngineUI(useGPU, loading) {
  engineChipText.textContent = loading ? "…" : (useGPU ? "GPU" : "CPU");
  engineStatusBox.classList.toggle("cpu-mode", !useGPU);
  engineStatusText.textContent = loading
    ? "Switching inference engine…"
    : (useGPU
        ? "GPU delegate active — hand-tracking inference offloaded to your RTX 3050 via WebGL."
        : "CPU delegate active — inference running on your processor via WASM SIMD.");
}

async function initEngine(useGPU) {
  modelSwitching = true;
  updateEngineUI(useGPU, true);
  try {
    if (handLandmarker) {
      try { handLandmarker.close(); } catch (_) { /* no-op */ }
      handLandmarker = null;
    }
    const vision = await FilesetResolver.forVisionTasks(WASM_BASE_URL);
    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: MODEL_URL,
        delegate: useGPU ? "GPU" : "CPU"
      },
      runningMode: "VIDEO",
      numHands: 1,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.55,
      minTrackingConfidence: 0.55
    });
    gpuEnabled = useGPU;
    updateEngineUI(useGPU, false);
    return true;
  } catch (err) {
    console.error("Engine init failed:", err);
    if (useGPU) {
      createToast("GPU unavailable — falling back to CPU", "triangle-exclamation");
      gpuToggle.checked = false;
      modelSwitching = false;
      return initEngine(false);
    }
    updateEngineUI(false, false);
    throw err;
  } finally {
    modelSwitching = false;
  }
}

gpuToggle.addEventListener("change", async () => {
  gpuToggle.disabled = true;
  try { await initEngine(gpuToggle.checked); }
  finally { gpuToggle.disabled = false; }
});

/* ============================================================
   CAMERA SETUP
   ============================================================ */
async function setupCamera() {
  bootStatus.textContent = "Requesting camera access…";
  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      facingMode: "user",
      frameRate: { ideal: 30, max: 60 }
    },
    audio: false
  });
  video.srcObject = stream;
  await new Promise((resolve) => {
    if (video.readyState >= 1) resolve();
    else video.onloadedmetadata = () => resolve();
  });
  await video.play();
}

/* ============================================================
   UI WIRING
   ============================================================ */
glowToggle.addEventListener("change", () => { glowEnabled = glowToggle.checked; });
cameraVisToggle.addEventListener("change", () => {
  video.classList.toggle("cam-hidden", !cameraVisToggle.checked);
});
reticleToggle.addEventListener("change", () => { reticleEnabled = reticleToggle.checked; });

undoBtn.addEventListener("click", performUndo);
redoBtn.addEventListener("click", performRedo);
clearBtn.addEventListener("click", performClear);
snapshotBtn.addEventListener("click", performSnapshot);

qbUndo.addEventListener("click", performUndo);
qbModeToggle.addEventListener("click", toggleMode);
qbSnapshot.addEventListener("click", performSnapshot);

sidebarToggleBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
document.addEventListener("click", (e) => {
  if (window.innerWidth > 880) return;
  if (!sidebar.classList.contains("open")) return;
  if (sidebar.contains(e.target) || sidebarToggleBtn.contains(e.target)) return;
  sidebar.classList.remove("open");
});

fullscreenBtn.addEventListener("click", () => {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen().catch(() => {});
  else document.exitFullscreen();
});

helpToggleBtn.addEventListener("click", () => helpOverlay.classList.toggle("hidden"));
helpCloseBtn.addEventListener("click", () => helpOverlay.classList.add("hidden"));
helpOverlay.addEventListener("click", (e) => { if (e.target === helpOverlay) helpOverlay.classList.add("hidden"); });

window.addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && k === "z" && !e.shiftKey) { e.preventDefault(); performUndo(); return; }
  if ((e.ctrlKey || e.metaKey) && (k === "y" || (k === "z" && e.shiftKey))) { e.preventDefault(); performRedo(); return; }

  switch (k) {
    case "c": performClear(); break;
    case "s": performSnapshot(); break;
    case "g": glowToggle.checked = !glowToggle.checked; glowToggle.dispatchEvent(new Event("change")); break;
    case "m": toggleMode(); break;
    case "f": fullscreenBtn.click(); break;
    case "i": helpOverlay.classList.toggle("hidden"); break;
    default:
      if (/^[1-7]$/.test(k)) {
        const idx = parseInt(k, 10) - 1;
        const swatches = Array.from(paletteDock.querySelectorAll(".swatch"));
        if (swatches[idx]) selectColor(swatches[idx].dataset.color);
      }
  }
});

bootRetryBtn.addEventListener("click", () => {
  bootRetryBtn.classList.add("hidden");
  boot();
});

/* ============================================================
   BOOT SEQUENCE
   ============================================================ */
function setBootProgress(pct) { bootBarFill.style.width = pct + "%"; }

async function boot() {
  bootOverlay.classList.remove("fade-out");
  try {
    setBootProgress(10);
    await setupCamera();
    setBootProgress(40);
    bootStatus.textContent = "Camera online. Loading WebGL hand-tracking model…";
    resizeCanvases();

    await initEngine(gpuToggle.checked);
    setBootProgress(85);
    bootStatus.textContent = "Calibrating neural reticle…";

    requestAnimationFrame(tick);
    setBootProgress(100);
    bootStatus.textContent = "Ready.";
    setTimeout(() => bootOverlay.classList.add("fade-out"), 450);
  } catch (err) {
    console.error("Boot failed:", err);
    bootStatus.textContent = (err && err.name === "NotAllowedError")
      ? "Camera access denied. Please allow camera permissions and retry."
      : "Something went wrong starting Cherry Air Draw. Please retry.";
    bootRetryBtn.classList.remove("hidden");
  }
}

/* ============================================================
   INITIAL UI SYNC + LAUNCH
   ============================================================ */
updateModeUI();
updateBrushReadoutUI();
updateUndoRedoButtons();
updateEngineUI(gpuToggle.checked, false);
resizeCanvases();

boot();
