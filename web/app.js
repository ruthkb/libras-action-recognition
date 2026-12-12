// Live demo: webcam → MediaPipe (hands, pose, segmenter) → overlays and the GRU, all on this device.
import { createDetectors, frameFeatures, normalise, resample, crop169, PROC_W, PROC_H, POSE_IDX } from "./features.js";
import { loadGRU, softmax } from "./gru.js";

const LABELS = { acontecer: "acontecer", aluno: "aluno", amarelo: "amarelo", america: "américa",
  aproveitar: "aproveitar", bala: "bala", banco: "banco", banheiro: "banheiro", barulho: "barulho", cinco: "cinco" };
const HAND_EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const POSE_EDGES = [[1,2],[1,3],[3,5],[2,4],[4,6]];   // indices into POSE_IDX: shoulders, elbows, wrists
const HAND_COLOURS = ["#14a39a", "#d99a1e"];          // slot 0 / slot 1
const HAND_COLOURS_2015 = ["#d99a1e", "#d99a1e80"];   // 2015 look: one amber path, the second hand fainter
const RECORD_MS = 4400;                               // MINDS-Libras clips: median 132 frames at 30 fps
const BG_LEARN_FRAMES = 50, BG_W = 320, BG_H = 180;   // 2015: MOG2 learns 50 frames, then learningRate 0

const $ = (s) => document.querySelector(s);
const view = $("#view"), vctx = view.getContext("2d");
const proc = Object.assign(document.createElement("canvas"), { width: PROC_W, height: PROC_H });
const small = Object.assign(document.createElement("canvas"), { width: 640, height: 360 });
const bgc = Object.assign(document.createElement("canvas"), { width: BG_W, height: BG_H });
const state = {
  mode: "translate", bgMethod: "2026", det: null, gru: null, video: null, ts: 0,
  trails: [[], []], recording: null, word: null, bg: { n: 0, sum: null, model: null },
  fps: 0, last: 0, delegate: "",
};
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

// ---------- UI ----------
document.querySelectorAll(".modes button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
document.querySelectorAll(".switch button").forEach((b) => b.addEventListener("click", () => setBg(b.dataset.bg)));
$("#startBtn").addEventListener("click", () => start());
$("#fileInput").addEventListener("change", (e) => e.target.files[0] && start(e.target.files[0]));
$("#signBtn").addEventListener("click", startSign);
document.querySelectorAll("[data-clear]").forEach((b) => b.addEventListener("click", () => (state.trails = [[], []])));
$("#relearnBtn").addEventListener("click", resetBackground);
addEventListener("keydown", (e) => {
  if (e.code === "Space" && state.mode === "translate" && !$("#signBtn").disabled && e.target.tagName !== "BUTTON") {
    e.preventDefault(); startSign();
  }
});

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".modes button").forEach((b) => b.setAttribute("aria-selected", b.dataset.mode === mode));
  document.querySelectorAll("[data-show]").forEach((el) => (el.hidden = el.dataset.show !== mode));
  state.trails = [[], []];
  if (mode !== "translate") { state.word = null; overlay(""); }
  if (mode === "background" && state.bgMethod === "2015") resetBackground();
}
function setBg(method) {
  state.bgMethod = method;
  document.querySelectorAll(".switch button").forEach((b) => b.setAttribute("aria-checked", b.dataset.bg === method));
  document.querySelectorAll("[data-bg-hint]").forEach((el) => (el.hidden = el.dataset.bgHint !== method));
  $("#relearnBtn").hidden = method !== "2015";
  state.trails = [[], []];
  if (method === "2015") resetBackground();
}
const overlay = (html) => ($("#overlay").innerHTML = html);
const status = (s) => ($("#status").textContent = s);

// ---------- start ----------
async function start(file) {
  $("#startBtn").disabled = true;
  status("Loading models (~12 MB, once)…");
  try {
    let video;
    if (file) {   // a recorded video, looped: same processing as the camera
      video = Object.assign(document.createElement("video"), { src: URL.createObjectURL(file), muted: true, playsInline: true, loop: true });
    } else {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false });
      video = Object.assign(document.createElement("video"), { srcObject: stream, muted: true, playsInline: true });
    }
    await video.play();
    state.video = video;
    await loadModels();
    $("#start").hidden = true;
    $("#signBtn").disabled = false;
    loop();
  } catch (e) {
    $("#startBtn").disabled = false;
    status(e.name === "NotAllowedError" ? "Camera permission was refused." : "Could not start: " + e.message);
    console.error(e);
  }
}

async function loadModels() {
  state.gru = state.gru || await loadGRU("model/");
  if (state.det) return;
  try { state.det = await createDetectors({ delegate: "GPU" }); state.delegate = "GPU"; }
  catch { state.det = await createDetectors({ delegate: "CPU" }); state.delegate = "CPU"; }
}

// Developer hook for automated checks (?debug): drive frame() with any drawable instead of a camera.
if (new URLSearchParams(location.search).has("debug")) window.__demo = { state, frame, classify, setMode, setBg, loadModels };

function nextTs() { const t = Math.max(Math.round(performance.now()), state.ts + 1); state.ts = t; return t; }

// ---------- main loop ----------
function loop() {
  const v = state.video;
  const tick = () => { frame(); v.requestVideoFrameCallback ? v.requestVideoFrameCallback(tick) : requestAnimationFrame(tick); };
  tick();
}

function frame() {
  const v = state.video;
  if (!v.videoWidth) return;
  crop169(v, proc, v.videoWidth, v.videoHeight);   // NOT mirrored: same convention as the training videos
  const ts = nextTs();
  const hands = state.det.hands.detectForVideo(proc, ts);
  const pose = state.det.pose.detectForVideo(proc, ts);

  if (state.recording) state.recording.feats.push(frameFeatures(hands, pose));
  updateTrails(hands);

  vctx.save();
  vctx.setTransform(-1, 0, 0, 1, PROC_W, 0);   // mirror the display only
  if (state.mode === "background") {
    // The path and the hands drawn over the cut-out, as the 2015 system drew them over its foreground image.
    if (drawBackground(ts)) {
      const colours = state.bgMethod === "2015" ? HAND_COLOURS_2015 : HAND_COLOURS;
      drawTrails(colours, state.bgMethod === "2015" ? 4 : 6);
      drawSkeleton(hands, null, colours);
    }
  } else {
    vctx.drawImage(proc, 0, 0);
    drawTrails();
    drawSkeleton(hands, pose);
  }
  vctx.restore();
  if (state.mode === "translate" && state.word) drawWord(state.word);

  const now = performance.now();
  if (state.last) state.fps = 0.9 * state.fps + 0.1 * (1000 / (now - state.last));
  state.last = now;
  status(`${state.fps.toFixed(0)} fps · ${state.delegate} · ${v.videoWidth}×${v.videoHeight} camera, 16:9 crop`);
}

function updateTrails(hands) {
  const seen = [false, false];
  hands.landmarks.forEach((lms, n) => {
    const slot = hands.handedness[n][0].categoryName === "Left" ? 0 : 1;
    let x = 0, y = 0; for (const p of lms) { x += p.x; y += p.y; }
    state.trails[slot].push([x / lms.length * PROC_W, y / lms.length * PROC_H]);
    if (state.trails[slot].length > 200) state.trails[slot].shift();   // OpenTLD Trajectory(200), as in 2015
    seen[slot] = true;
  });
  for (const s of [0, 1]) if (!seen[s] && state.trails[s].length) state.trails[s].push(null);   // gap, like (-1,-1)
}

function drawTrails(colours = HAND_COLOURS, width = 6) {
  vctx.lineWidth = width; vctx.lineJoin = vctx.lineCap = "round";
  state.trails.forEach((trail, slot) => {
    vctx.strokeStyle = colours[slot];
    vctx.beginPath(); let pen = false;
    for (const p of trail) {
      if (!p) { pen = false; continue; }
      pen ? vctx.lineTo(p[0], p[1]) : vctx.moveTo(p[0], p[1]); pen = true;
    }
    vctx.stroke();
  });
}

function drawSkeleton(hands, pose, colours = HAND_COLOURS) {
  if (pose && pose.landmarks && pose.landmarks[0]) {
    const lm = POSE_IDX.map((i) => pose.landmarks[0][i]);
    vctx.strokeStyle = "#ffffffb0"; vctx.lineWidth = 3;
    for (const [a, b] of POSE_EDGES) line(lm[a].x * PROC_W, lm[a].y * PROC_H, lm[b].x * PROC_W, lm[b].y * PROC_H);
  }
  hands.landmarks.forEach((lms, n) => {
    const slot = hands.handedness[n][0].categoryName === "Left" ? 0 : 1;
    vctx.strokeStyle = colours[slot]; vctx.lineWidth = 3;
    for (const [a, b] of HAND_EDGES) line(lms[a].x * PROC_W, lms[a].y * PROC_H, lms[b].x * PROC_W, lms[b].y * PROC_H);
    vctx.fillStyle = "#fff";
    for (const p of lms) { vctx.beginPath(); vctx.arc(p.x * PROC_W, p.y * PROC_H, 4, 0, 7); vctx.fill(); }
  });
}
function line(x0, y0, x1, y1) { vctx.beginPath(); vctx.moveTo(x0, y0); vctx.lineTo(x1, y1); vctx.stroke(); }

// The word, written over the video as the 2015 prototype did.
function drawWord(word) {
  vctx.font = "700 96px Archivo, system-ui, sans-serif";
  vctx.lineWidth = 14; vctx.strokeStyle = "#000"; vctx.fillStyle = "#fff"; vctx.lineJoin = "round";
  vctx.strokeText(word, 48, 120); vctx.fillText(word, 48, 120);
}

// ---------- background removal ----------
// Draws the cut-out; returns false while the 2015 model is still learning (no path drawn then).
function drawBackground(ts) {
  if (state.bgMethod === "2026") {
    small.getContext("2d").drawImage(proc, 0, 0, small.width, small.height);
    state.det.seg.segmentForVideo(small, ts, (res) => {
      const mask = res.confidenceMasks[0].getAsFloat32Array();
      const sctx = small.getContext("2d"), img = sctx.getImageData(0, 0, small.width, small.height), d = img.data;
      for (let i = 0; i < mask.length; i++) d[4 * i + 3] = Math.min(255, Math.max(0, (mask[i] - 0.35) * 600));
      sctx.putImageData(img, 0, 0);
    });
    vctx.fillStyle = "#000"; vctx.fillRect(0, 0, PROC_W, PROC_H);   // black, as the 2015 foreground image
    vctx.drawImage(small, 0, 0, PROC_W, PROC_H);
    return true;
  }
  // 2015: per-pixel background model learned over the first 50 frames, then frozen (MOG2 with learningRate 0).
  const bctx = bgc.getContext("2d");
  bctx.drawImage(proc, 0, 0, BG_W, BG_H);
  const img = bctx.getImageData(0, 0, BG_W, BG_H), d = img.data, bg = state.bg;
  if (bg.n < BG_LEARN_FRAMES) {
    if (!bg.sum) bg.sum = new Float32Array(BG_W * BG_H * 3);
    for (let i = 0, j = 0; i < d.length; i += 4, j += 3) { bg.sum[j] += d[i]; bg.sum[j + 1] += d[i + 1]; bg.sum[j + 2] += d[i + 2]; }
    bg.n++;
    if (bg.n === BG_LEARN_FRAMES) { bg.model = bg.sum.map((v) => v / BG_LEARN_FRAMES); state.trails = [[], []]; }
    vctx.drawImage(proc, 0, 0);
    vctx.restore(); vctx.save();
    overlay(`<span class="small">Learning the background: ${bg.n}/${BG_LEARN_FRAMES}<br>step out of the frame</span>`);
    vctx.setTransform(-1, 0, 0, 1, PROC_W, 0);
    return false;
  }
  overlay("");
  for (let i = 0, j = 0; i < d.length; i += 4, j += 3) {
    const diff = Math.abs(d[i] - bg.model[j]) + Math.abs(d[i + 1] - bg.model[j + 1]) + Math.abs(d[i + 2] - bg.model[j + 2]);
    if (diff < 60) { d[i] = d[i + 1] = d[i + 2] = 0; }   // background → black, as the 2015 foreground image
  }
  bctx.putImageData(img, 0, 0);
  vctx.imageSmoothingEnabled = false;
  vctx.drawImage(bgc, 0, 0, PROC_W, PROC_H);
  vctx.imageSmoothingEnabled = true;
  return true;
}
function resetBackground() { state.bg = { n: 0, sum: null, model: null }; state.trails = [[], []]; }

// ---------- translation ----------
async function startSign() {
  if (state.recording || !state.det) return;
  $("#signBtn").disabled = true;
  state.word = null; $("#top3").innerHTML = "";
  for (const n of [3, 2, 1]) { overlay(String(n)); await sleep(700); }
  overlay('<span class="small">● signing</span>');
  state.trails = [[], []];
  state.recording = { feats: [], t0: performance.now() };
  await sleep(RECORD_MS);
  const feats = state.recording.feats; state.recording = null;
  overlay("");
  $("#signBtn").disabled = false;
  classify(feats);
}

function classify(feats) {
  if (feats.length < 8) { status("Too few frames captured; try again."); return; }
  const probs = softmax(state.gru.run(resample(normalise(feats), state.gru.meta.T)));
  const ranked = probs.map((p, i) => [p, state.gru.classes[i]]).sort((a, b) => b[0] - a[0]);
  state.word = LABELS[ranked[0][1]];
  $("#top3").innerHTML = ranked.slice(0, 3).map(([p, c]) =>
    `<li>${LABELS[c]}<span>${(100 * p).toFixed(0)} %</span><i><b style="width:${(100 * p).toFixed(1)}%"></b></i></li>`).join("")
    + (ranked[0][0] < 0.5 ? `<li class="hint">Not sure. Check the reference below and try again.</li>` : "");
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- reference signs (landmarks only) ----------
(async () => {
  const ref = await (await fetch("model/signs.json")).json();
  const grid = $("#signGrid");
  for (const [sign, frames] of Object.entries(ref.signs)) {
    const btn = document.createElement("button"); btn.className = "sign";
    const c = Object.assign(document.createElement("canvas"), { width: 320, height: 180 });
    btn.append(c, Object.assign(document.createElement("span"), { textContent: LABELS[sign] }));
    btn.setAttribute("aria-label", `Reference for ${LABELS[sign]}`);
    btn.addEventListener("click", () => {
      const big = btn.classList.toggle("big");
      grid.querySelectorAll(".sign.big").forEach((o) => o !== btn && o.classList.remove("big"));
      if (big) btn.scrollIntoView({ block: "nearest", behavior: reduceMotion ? "auto" : "smooth" });
    });
    grid.append(btn);
    animateSign(c, frames, ref.fps);
  }
})();

function animateSign(canvas, frames, fps) {
  const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height, o = POSE_IDX.length * 2;
  // fit the signer's landmarks (all frames) into the canvas; frame coordinates are 16:9 like the canvas
  let x0 = 1, x1 = 0, y0 = 1, y1 = 0;
  const grow = (x, y) => { if (x || y) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } };
  for (const f of frames) {
    for (let k = 0; k < POSE_IDX.length; k++) grow(f[2 * k], f[2 * k + 1]);
    for (const slot of [0, 1]) if (f[f.length - 2 + slot]) for (let j = 0; j < 21; j++) grow(f[o + slot * 63 + 3 * j], f[o + slot * 63 + 3 * j + 1]);
  }
  const s = 0.88 * Math.min(1 / (x1 - x0), (9 / 16) / (y1 - y0));
  const tx = (x) => ((x - (x0 + x1) / 2) * s + 0.5) * W, ty = (y) => ((y - (y0 + y1) / 2) * s * (16 / 9) + 0.5) * H;
  let i = 0;
  const draw = () => {
    const f = frames[i];
    ctx.setTransform(-1, 0, 0, 1, W, 0);   // mirrored, like the camera view
    ctx.fillStyle = "#111114"; ctx.fillRect(0, 0, W, H);
    ctx.lineWidth = 3; ctx.lineCap = "round"; ctx.strokeStyle = "#ffffff90";
    const P = (k) => [tx(f[2 * k]), ty(f[2 * k + 1])];
    for (const [a, b] of POSE_EDGES) {
      if (!f[2 * a] || !f[2 * b]) continue;
      const [x0, y0] = P(a), [x1, y1] = P(b); ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    }
    for (const slot of [0, 1]) {
      if (!f[f.length - 2 + slot]) continue;
      ctx.strokeStyle = HAND_COLOURS[slot];
      const q = (j) => [tx(f[o + slot * 63 + 3 * j]), ty(f[o + slot * 63 + 3 * j + 1])];
      for (const [a, b] of HAND_EDGES) {
        const [x0, y0] = q(a), [x1, y1] = q(b); ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      }
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    if (!reduceMotion) { i = (i + 1) % frames.length; setTimeout(draw, 1000 / fps); }
  };
  if (reduceMotion) i = Math.floor(frames.length / 2);
  draw();
}
