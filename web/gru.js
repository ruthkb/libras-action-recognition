// The modern sign classifier (modern/train_eval.py SignGRU) in plain JavaScript: no ML runtime needed.
// Linear(142→128) → LayerNorm → GELU → bidirectional GRU(128) → mean over time → Linear(256→classes).
// Weights come from scripts/export_web.py; web/check.html compares the logits with PyTorch.

export async function loadGRU(base = "model/") {
  const meta = await (await fetch(base + "gru_minds.json")).json();
  const buf = new Float32Array(await (await fetch(base + "gru_minds.bin")).arrayBuffer());
  const W = {};
  for (const t of meta.tensors) W[t.name] = buf.subarray(t.offset, t.offset + t.length);
  return { meta, classes: meta.classes, run: (x) => forward(W, meta, x) };
}

// y = W x + b, W row-major (out × in)
function linear(W, b, x, out, inp) {
  const y = new Float32Array(out);
  for (let o = 0; o < out; o++) {
    let s = b ? b[o] : 0;
    const row = o * inp;
    for (let i = 0; i < inp; i++) s += W[row + i] * x[i];
    y[o] = s;
  }
  return y;
}

// erf, Abramowitz & Stegun 7.1.26 (max error 1.5e-7), for PyTorch's exact GELU
function erf(x) {
  const s = Math.sign(x); x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const sigmoid = (v) => 1 / (1 + Math.exp(-v));

function gruDirection(W, suffix, xs, H, reverse) {
  const Wih = W["gru.weight_ih_l0" + suffix], Whh = W["gru.weight_hh_l0" + suffix];
  const bih = W["gru.bias_ih_l0" + suffix], bhh = W["gru.bias_hh_l0" + suffix];
  const T = xs.length, out = new Array(T);
  let h = new Float32Array(H);
  for (let k = 0; k < T; k++) {
    const t = reverse ? T - 1 - k : k;
    const gi = linear(Wih, bih, xs[t], 3 * H, H);   // rows: r, z, n
    const gh = linear(Whh, bhh, h, 3 * H, H);
    const hn = new Float32Array(H);
    for (let j = 0; j < H; j++) {
      const r = sigmoid(gi[j] + gh[j]);
      const z = sigmoid(gi[H + j] + gh[H + j]);
      const n = Math.tanh(gi[2 * H + j] + r * gh[2 * H + j]);
      hn[j] = (1 - z) * n + z * h[j];
    }
    h = hn; out[t] = h;
  }
  return out;
}

// x: array of T Float32Array(feat_dim), already normalised and resampled. Returns logits.
function forward(W, meta, x) {
  const H = meta.hidden, F = meta.feat_dim;
  const xs = x.map((f) => {
    const a = linear(W["inp.0.weight"], W["inp.0.bias"], f, H, F);
    let mu = 0; for (const v of a) mu += v; mu /= H;
    let va = 0; for (const v of a) va += (v - mu) ** 2; va /= H;
    const inv = 1 / Math.sqrt(va + 1e-5);
    for (let j = 0; j < H; j++) {
      const v = (a[j] - mu) * inv * W["inp.1.weight"][j] + W["inp.1.bias"][j];
      a[j] = 0.5 * v * (1 + erf(v / Math.SQRT2));
    }
    return a;
  });
  const fw = gruDirection(W, "", xs, H, false), bw = gruDirection(W, "_reverse", xs, H, true);
  const pooled = new Float32Array(2 * H);
  for (let t = 0; t < xs.length; t++)
    for (let j = 0; j < H; j++) { pooled[j] += fw[t][j]; pooled[H + j] += bw[t][j]; }
  for (let j = 0; j < 2 * H; j++) pooled[j] /= xs.length;
  return linear(W["head.1.weight"], W["head.1.bias"], pooled, meta.classes.length, 2 * H);
}

export function softmax(logits) {
  const m = Math.max(...logits), e = Array.from(logits, (v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
