# CHERRY AIR DRAW

**Draw in mid-air using nothing but your webcam and your hand.**

100% client-side. No servers. No databases. No API keys. No build step. Free forever to host on GitHub Pages.

```
👆  point   →  draw           🤏  pinch        →  toggle draw/hover
✋  swipe   →  undo / redo    ✋  hold 2s       →  clear canvas
🎨  hover   →  air-pick color 📸  one click     →  transparent PNG export
```

---

## ✨ Features

| Feature | How it works |
|---|---|
| **Air Drawing Engine** | Tracks your index fingertip via MediaPipe's `HandLandmarker` (Tasks-Vision), running fully in-browser. |
| **Pinch-to-Toggle** | Touch your thumb and index fingertip together to flip between **Draw** and **Hover** mode. Hysteresis thresholds prevent jitter from rapidly re-triggering. |
| **CPU / RTX GPU Toggle** | A real switch — it re-creates the `HandLandmarker` with `delegate: "GPU"` (WebGL compute) or `delegate: "CPU"` (WASM/SIMD) on the fly. |
| **Dynamic Brush Size** | The on-screen distance between your wrist and middle-finger knuckle is used as a live proxy for hand distance — move closer to camera = thicker stroke, pull back = finer stroke. |
| **Air Gestures** | Open-palm quick swipe left/right = Undo/Redo. Open palm held nearly still for 2 seconds = clear the canvas, with a live countdown ring. |
| **Smart Color Palette** | Hover your fingertip over a swatch docked at the top of the canvas for ~1 second to select that color — a radial progress ring fills in as confirmation. |
| **Neon Glow Engine** | Canvas `shadowBlur`/`shadowColor` bloom, toggleable, scaled to brush size so it stays sharp instead of muddy. |
| **Local Snapshot Engine** | Re-renders your full vector stroke history onto an offscreen canvas at **2× resolution** and downloads it as a transparent PNG — no upload, ever. |
| **Eraser** | A dedicated palette swatch switches to `destination-out` compositing instead of normal painting. |
| **Full Undo/Redo History** | Strokes are stored as normalized vector point lists (not pixels), so undo/redo and window-resizing always replay perfectly crisp. |

Everything is rendered with two stacked `<canvas>` layers (persistent strokes + a per-frame HUD/reticle layer) inside a single mirrored "optical stage," so on-screen drawing always lines up naturally with your selfie-view webcam — the way a mirror would.

---

## 🗂 Folder Structure

```
air-draw/
├── index.html       Semantic layout, Tailwind + FontAwesome + Google Fonts CDN links
├── styles.css        Glassmorphism panels, neon tokens, HUD reticle & scanline animations
├── app.js            Webcam + MediaPipe HandLandmarker + gesture math + canvas engine
├── README.md         You are here
└── .gitignore
```

No `package.json`, no `node_modules`, no bundler. Open `index.html` (served over HTTP/HTTPS — see below) and it runs.

---

## 🚀 Run It Locally

Browsers block camera access on `file://` pages, so you need a tiny local server (still 100% free, no install required beyond what you already have):

**Option A — Python (already on most machines):**
```bash
cd cherryair-draw
python3 -m http.server 8080
```
Then open `http://localhost:8080`.

**Option B — Node (if you have it):**
```bash
npx serve .
```

**Option C — VS Code:** install the "Live Server" extension, right-click `index.html` → *Open with Live Server*.

> Camera access requires either `localhost` or HTTPS — both are fine. A plain `file://` URL will *not* be granted camera permission by Chrome/Edge/Firefox.

---

## 🎮 Gesture Guide

| Gesture | Action |
|---|---|
| Point with index finger (Draw mode) | Draws a stroke |
| Pinch thumb + index tip | Toggle **Draw ⇄ Hover** |
| Move hand closer / farther from camera | Brush gets thicker / thinner live |
| Open palm, quick swipe left | **Undo** |
| Open palm, quick swipe right | **Redo** |
| Open palm, held nearly still for 2s | **Clear** canvas (watch the red countdown ring) |
| Hold fingertip over a top color swatch for ~1s | **Select** that color |

## ⌨️ Keyboard Shortcuts

| Key | Action |
|---|---|
| `Ctrl/Cmd + Z` | Undo |
| `Ctrl/Cmd + Y` (or `Ctrl+Shift+Z`) | Redo |
| `C` | Clear canvas |
| `S` | Save snapshot (transparent PNG) |
| `G` | Toggle neon glow |
| `M` | Toggle Draw / Hover mode |
| `F` | Toggle fullscreen |
| `1`–`7` | Quick-select a palette color |
| `I` | Toggle the in-app gesture guide |

---

## 🖥️ Tuned For: Ryzen/Intel + RTX 3050 (4GB) · 16GB RAM

This build was specifically tuned for a **mid-range CPU + RTX 3050 4GB laptop/desktop** rather than assuming a top-tier workstation GPU. Concretely:

- **Single-hand tracking (`numHands: 1`)** — halves inference cost vs. dual-hand tracking, which matters on a 4GB VRAM budget, and is plenty for every gesture in this app.
- **`delegate: "GPU"`** uses MediaPipe's WebGL compute path, which maps onto the RTX 3050's shader cores — turn it on in the sidebar's **RTX GPU Acceleration** switch. If your browser/driver can't initialize a GPU delegate (e.g., hardware acceleration disabled), the app automatically and gracefully falls back to CPU and tells you so via a toast.
- **`devicePixelRatio` is capped at 2.5×** when sizing the drawing canvases, so a 4K/Retina-class display doesn't quietly force the GPU to rasterize an oversized canvas every frame.
- **Vector stroke storage** (not pixel `ImageData` snapshots) keeps undo/redo and resize replays cheap on both CPU and GPU memory.
- **Capture resolution is requested at an ideal 1280×720 @ 30–60fps** — high enough for accurate landmark tracking, low enough to avoid saturating USB/webcam bandwidth or the inference pipeline. The drawing canvas itself can still fill a full 1080p+ viewport; only the *tracking* input resolution is kept modest.

### Getting the most out of your RTX 3050

1. Visit `chrome://gpu` (Chrome/Edge) and confirm **"Hardware accelerated"** next to WebGL / WebGL2 / Video Decode. If it says "disabled," enable hardware acceleration in your browser's `Settings → System`.
2. Keep this tab focused and avoid running other GPU-heavy tabs (video calls, other WebGL apps) at the same time — a 4GB card is shared across everything Chrome is doing.
3. Use a recent Chrome or Edge release; WebGL delegate performance in MediaPipe Tasks-Vision improves with browser/driver updates.
4. If you notice stutter, flip the sidebar's RTX toggle to **CPU** — on many laptops, CPU WASM/SIMD inference for a single hand is actually fast enough to be indistinguishable, and it frees the GPU entirely for canvas compositing.
5. Lower ambient/backlighting glare and keep your hand ~30–80cm from the webcam for the most stable landmark confidence.

---

## 🧠 How the Tracking Math Works (for the curious)

- **Mirroring without manual flip math:** the video element and both canvases live inside one container (`#opticalStage`) that's mirrored once via `transform: scaleX(-1)`. All drawing/cursor math uses *raw, unmirrored* landmark coordinates — the CSS transform handles the visual mirroring for free, so strokes always land exactly under your fingertip as you see it.
- **Pinch detection** compares the thumb-tip↔index-tip distance against the wrist↔middle-knuckle distance (a scale-invariant "hand span" reference), with two different enter/exit thresholds (hysteresis) so the pinch state doesn't flicker right at the boundary.
- **Dynamic brush size** maps that same hand-span value (in raw camera pixels, independent of your window size) onto a brush-diameter range.
- **Open-palm detection** counts how many of the four non-thumb fingers have their tip farther from the wrist than their PIP joint by a margin — rotation-invariant, so it works at any wrist angle.
- **Swipe gestures** track the palm-center's horizontal position over a rolling ~350ms window and fire once velocity crosses a threshold, then enter an 800ms cooldown.
- **Hold-to-clear** starts a timer the instant an open palm appears and resets it any time the palm drifts more than ~22px from its anchor point — so it really does require holding still.
- **Strokes are stored normalized** (`0–1` range relative to canvas size, not raw pixels), so resizing the window, undo/redo, and the 2× snapshot export all replay the exact same vector data at whatever resolution is needed.

All tunable constants (thresholds, durations, brush range, etc.) live at the top of `app.js` if you want to retune feel for your camera/lighting.

---

## 🌐 Browser Support

| Browser | Status |
|---|---|
| Chrome / Edge (recent) | ✅ Best — full GPU delegate support |
| Firefox (recent) | ✅ Works — GPU delegate support varies by version, falls back to CPU automatically |
| Safari (recent macOS/iOS) | ⚠️ Works, but WebGL delegate availability is less consistent — CPU mode is reliable |
| Any browser without `getUserMedia` | ❌ Not supported (very old browsers only) |

---

## 🔒 Privacy

No video frame, image, landmark, or stroke ever leaves your device. There is no backend, no analytics call, no telemetry, and no network request beyond loading the static CDN libraries themselves (Tailwind, FontAwesome, Google Fonts, MediaPipe's WASM/model files). Camera access is a standard browser permission you grant per-tab and can revoke at any time.

---

## 🛠 Tech Stack

- **MediaPipe Tasks-Vision** (`HandLandmarker`) — CDN-loaded, GPU(WebGL)/CPU(WASM) selectable delegate
- **Vanilla JavaScript (ES Modules)** — no framework, no bundler
- **Canvas2D** — stroke rendering, neon glow, transparent PNG export
- **TailwindCSS (CDN)** + a hand-written `styles.css` for the bespoke glass/neon HUD chrome
- **FontAwesome** — icons
- **Google Fonts** — Orbitron (display), Space Grotesk (body), JetBrains Mono (data/HUD)

---

## 📄 License
Do whatever you want with this. No warranty — it's a creative tool, not flight-control software.