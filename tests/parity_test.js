// app/voltarget.js against src/strategy.py (outputs/parity.json), then the built page in Chromium.
const fs = require("fs"), path = require("path");
const root = path.resolve(__dirname, "..");
const V = require(path.join(root, "app/voltarget.js"));
const P = JSON.parse(fs.readFileSync(path.join(root, "outputs/parity.json"), "utf8"));
const A = JSON.parse(fs.readFileSync(path.join(root, "outputs/app_data.json"), "utf8"));
let gap = 0, n = 0;
const rf1 = A.rf.slice(1);
for (const c of P) {
  const w = V.weights(A.fc[c.model], c.t, c.cap, c.band), r = V.backtest(w, A.spy, A.rf, c.cost), p = V.perf(r, rf1);
  r.forEach((v, i) => { gap = Math.max(gap, Math.abs(v - c.ret[i])); n++; });
  for (const k of Object.keys(c.perf)) gap = Math.max(gap, Math.abs(p[k] - c.perf[k]) / Math.max(1, Math.abs(c.perf[k])));
}
console.log(`vol-target parity: ${P.length} cases, ${n} daily returns, max gap ${gap.toExponential(1)}`);
if (gap > 1e-10) process.exit(1);
(async () => {
  const { chromium } = require("playwright");
  const br = await chromium.launch(process.env.BP ? { executablePath: process.env.BP } : {});
  const p = await br.newPage({ viewport: { width: 1450, height: 1050 } });
  const errs = []; p.on("pageerror", e => errs.push(String(e)));
  if (process.env.PLOTLY_JS) await p.route(/cdnjs/, r => r.fulfill({ path: process.env.PLOTLY_JS, contentType: "text/javascript" }));
  await p.goto("file://" + path.join(root, "outputs/vol_targeting.html"));
  await p.waitForTimeout(3500);
  const st = await p.evaluate(() => window.__state);
  const g = Math.abs(st.sharpe - P[0].perf.sharpe);
  if (process.env.SHOT) await p.screenshot({ path: process.env.SHOT, fullPage: true });
  console.log(`browser (Lasso, 15%, 1.5x, 2 bps): Sharpe ${st.sharpe.toFixed(4)} vs ${P[0].perf.sharpe.toFixed(4)}; ${errs.length} page errors`);
  await br.close();
  if (errs.length || g > 1e-10) process.exit(1);
})();
