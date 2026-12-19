// Twin of src/strategy.py: weights with cap and band, backtest with costs, performance.
const VT = (() => {
  function weights(fc, target = 0.15, cap = 1.5, band = 0) {
    const td = target / Math.sqrt(252), w = new Array(fc.length); let cur = Math.min(cap, td / Math.sqrt(fc[0]));
    for (let i = 0; i < fc.length; i++) { const x = Math.min(cap, td / Math.sqrt(fc[i])); if (Math.abs(x - cur) > band) cur = x; w[i] = cur; }
    return w;
  }
  function backtest(w, spy, rf, costBps = 2) {
    const n = w.length, r = new Array(n - 1);
    for (let t = 1; t < n; t++) { const prev = t >= 2 ? w[t - 2] : w[0]; r[t - 1] = w[t - 1] * spy[t] + (1 - w[t - 1]) * rf[t] - costBps / 1e4 * Math.abs(w[t - 1] - prev); }
    return r;
  }
  function perf(r, rf, days = 252) {
    const n = r.length, ex = r.map((v, i) => v - rf[i]);
    const mean = a => a.reduce((s, v) => s + v, 0) / a.length, sd = a => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1)); };
    let eq = 1, peak = 1, dd = 0; const curve = [];
    for (const v of r) { eq *= 1 + v; peak = Math.max(peak, eq); dd = Math.min(dd, eq / peak - 1); curve.push(eq); }
    let w5 = Infinity; for (let i = 0; i + 4 < n; i++) { let p = 1; for (let k = 0; k < 5; k++) p *= 1 + r[i + k]; w5 = Math.min(w5, p - 1); }
    const sorted = [...r].sort((a, b) => a - b), pos = 0.01 * (n - 1), lo = Math.floor(pos), q = sorted[lo] + (pos - lo) * (sorted[Math.min(lo + 1, n - 1)] - sorted[lo]);
    const tail = r.filter(v => v <= q);
    return { cagr: eq ** (days / n) - 1, vol: sd(r) * Math.sqrt(days), sharpe: mean(ex) / sd(ex) * Math.sqrt(days), max_dd: dd, worst_day: Math.min(...r), worst_5d: w5,
      cvar_1: mean(tail), total: eq - 1, curve };
  }
  return { weights, backtest, perf };
})();
if (typeof module !== "undefined") module.exports = VT;
