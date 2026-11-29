"""Build results/scaling_report.html: the readable, insight-led report for the scaling study.

    uv run python -m study.report_page
Reads results/study/{scaling_tabular,scaling_forecast,paired_tests}.csv, embeds the numbers as JSON and writes one
self-contained HTML file (no network, no libraries). Charts are drawn by a small inline script; every chart has a table view.
"""
import json

import pandas as pd

from bakeoff.config import RESULTS_DIR

S = RESULTS_DIR / "study"
SIZES = ["10k", "100k", "1m", "10m"]
SIZE_LABEL = {"10k": "10k", "100k": "100k", "1m": "1M", "10m": "10M"}
MAIN = ["autogluon", "traditional", "vertex_automl", "bqml"]      # fixed colour slots 1-4, in this order
NAME = {"autogluon": "AutoGluon", "traditional": "Hand-built ML", "vertex_automl": "Vertex AI AutoML", "bqml": "BigQuery ML",
        "snaive_7": "Seasonal naive (baseline)", "mean_28": "28-day mean (baseline)", "autogluon_best": "AutoGluon best quality"}


def _v(x):
    return None if pd.isna(x) else float(x)


def build_data() -> dict:
    tab, fc, pr = (pd.read_csv(S / f) for f in ("scaling_tabular.csv", "scaling_forecast.csv", "paired_tests.csv"))
    data = {"names": NAME, "main": MAIN, "sizes": [SIZE_LABEL[s] for s in SIZES]}
    for task, col in (("reg", "mae"), ("clf", "pr_auc")):
        d = tab[tab["task"] == task]
        curves = {}
        for c in MAIN:
            by = d[d["contender"] == c].set_index("size")
            curves[c] = [None if s not in by.index else {"v": _v(by.loc[s, col]), "lo": _v(by.loc[s, f"{col}_lo"]), "hi": _v(by.loc[s, f"{col}_hi"])}
                         for s in SIZES]
        h2h = []
        for c in [*MAIN, "autogluon_best"]:
            r = d[(d["contender"] == c) & (d["size"] == "1m")]
            if len(r):
                r = r.iloc[0]
                h2h.append({"key": c, "v": _v(r[col]), "lo": _v(r[f"{col}_lo"]), "hi": _v(r[f"{col}_hi"]),
                            "seconds": _v(r["seconds"]), "cost": _v(r["cost_usd"])})
        gap = []
        for s in SIZES:
            r = pr[(pr["task"] == task) & (pr["size"] == s) & (pr["a"] == "autogluon") & (pr["b"] == "traditional")].iloc[0]
            gap.append({"size": SIZE_LABEL[s], "gain": float(r["gain_a_over_b"]) * 100, "lo": float(r["diff_lo"]), "hi": float(r["diff_hi"]),
                        "real": str(r["verdict"]).startswith("autogluon")})
        data[task] = {"curves": curves, "h2h": h2h, "gap": gap}
    f95 = fc[fc["size"] == 95]
    fcurves = {}
    for c in MAIN:
        by = fc[fc["contender"] == c].set_index("size")
        fcurves[c] = [None if n not in by.index else {"v": _v(by.loc[n, "wape"]), "lo": _v(by.loc[n, "wape_lo"]), "hi": _v(by.loc[n, "wape_hi"])}
                      for n in (10, 30, 95)]
    h2h = []
    for c in [*MAIN, "snaive_7", "mean_28"]:
        r = f95[f95["contender"] == c].iloc[0]
        h2h.append({"key": c, "v": _v(r["wape"]), "lo": _v(r["wape_lo"]), "hi": _v(r["wape_hi"]), "seconds": None, "cost": _v(r["cost_usd"])})
    data["fc"] = {"curves": fcurves, "h2h": h2h, "x": ["10 series", "30 series", "95 series"]}
    # paired verdicts at 1M and 95 series, for tooltips: {task: {a|b: verdict}}
    data["verdicts"] = {}
    for task, size in (("reg", "1m"), ("clf", "1m"), ("fc", "95")):
        d = pr[(pr["task"] == task) & (pr["size"] == size)]
        data["verdicts"][task] = [{"a": r["a"], "b": r["b"], "gain": float(r["gain_a_over_b"]) * 100, "verdict": r["verdict"]} for _, r in d.iterrows()]
    return data


def cost_table(tab: pd.DataFrame) -> str:
    """Time, cost and memory per run at 1M and 10M rows, straight from scaling_tabular.csv (no hand-typed figures)."""
    g = tab.set_index(["task", "contender", "size"])

    def cell(task, c, s, col):
        try:
            v = g.loc[(task, c, s), col]
        except KeyError:
            return None
        return None if pd.isna(v) else float(v)

    def fmt_time(x):
        if x is None:
            return "not run"
        return f"{x:.0f} s" if x < 120 else (f"{x / 60:.1f} min" if x < 600 else (f"{x / 60:.0f} min" if x < 7200 else f"{x / 3600:.1f} h"))

    def pair(f, a, b):
        return f"{f(a)} &middot; {f(b)}"

    def fmt_cost(x, c):
        if c == "autogluon":
            return "VM only"
        if c == "traditional":
            return "$0"
        return "not run" if x is None else f"${x:.2f}"

    def fmt_gb(x):
        return "n/a (managed)" if x is None else f"{x:.1f} GB"

    LABEL = {"autogluon": "AutoGluon", "traditional": "Hand-built ML", "vertex_automl": "Vertex AI AutoML", "bqml": "BigQuery ML"}
    rows = []
    for c in MAIN:
        t1r, t1c = cell("reg", c, "1m", "seconds"), cell("clf", c, "1m", "seconds")
        t10r, t10c = cell("reg", c, "10m", "seconds"), cell("clf", c, "10m", "seconds")
        c1r, c1c = cell("reg", c, "1m", "cost_usd"), cell("clf", c, "1m", "cost_usd")
        c10r, c10c = cell("reg", c, "10m", "cost_usd"), cell("clf", c, "10m", "cost_usd")
        m10r, m10c = cell("reg", c, "10m", "peak_rss_gb"), cell("clf", c, "10m", "peak_rss_gb")
        mem = "not run" if t10r is None else (f"{fmt_gb(m10r)} &middot; {fmt_gb(m10c)}" if (m10r or m10c) else "n/a (managed)")
        rows.append(
            f"<tr><th scope='row'><i class='sw' style='background:var(--s{MAIN.index(c) + 1})'></i>{LABEL[c]}</th>"
            f"<td>{pair(fmt_time, t1r, t1c)}</td><td>{pair(lambda x, c=c: fmt_cost(x, c), c1r, c1c)}</td>"
            f"<td>{pair(fmt_time, t10r, t10c)}</td><td>{mem}</td><td>{pair(lambda x, c=c: fmt_cost(x, c), c10r, c10c)}</td></tr>")
    return ("<table class='tbl'><thead><tr><th>Contender</th><th>1M rows: time</th><th>1M rows: cost</th><th>10M rows: time</th>"
            "<th>10M rows: peak memory</th><th>10M rows: cost</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
            "<p class='note'>Each cell shows regression &middot; classification. Vertex AI was not run at 10M rows by design. "
            "Vertex is shown at the $21.75 planning figure; in practice it billed about 14% higher (roughly &#8377;2,150 a run, "
            "inferred from the credit balance). BigQuery ML is at list price, and BigQuery's free monthly tier probably covered it. "
            "AutoGluon's VM time for the whole 15-cell run was booked at about $2.78.</p>")


def write() -> None:
    tab = pd.read_csv(S / "scaling_tabular.csv")
    html = TEMPLATE.replace("/*__DATA__*/null", json.dumps(build_data())).replace("<!--__COSTTABLE__-->", cost_table(tab))
    (RESULTS_DIR / "scaling_report.html").write_text(html)
    print("wrote results/scaling_report.html")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which ML approach to pick</title>
<style>
:root{color-scheme:light;--bg:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--base:#8c8c8c;--good:#006c10;--wash:rgba(37,125,224,.08)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--bg:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;
--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--base:#7a7a7a;--good:#53c556;--wash:rgba(51,140,237,.14)}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--base:#7a7a7a;--good:#53c556;--wash:rgba(51,140,237,.14)}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:40px 16px 72px}
h1{font-size:clamp(28px,4.4vw,40px);line-height:1.15;margin:0 0 8px;font-weight:650;letter-spacing:-.01em}
h2{font-size:22px;margin:56px 0 6px;font-weight:650;letter-spacing:-.005em}
h3{font-size:16px;margin:0 0 4px;font-weight:650}
.lede{color:var(--ink2);font-size:18px;max-width:760px;margin:0 0 8px}
.sub{color:var(--ink2);margin:0 0 20px;max-width:760px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:20px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
@media (max-width:860px){.grid3{grid-template-columns:1fr 1fr}}
@media (max-width:640px){.grid2,.grid3{grid-template-columns:1fr}.wrap{padding-top:24px}}
.sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:8px;vertical-align:baseline}
.k{display:flex;flex-direction:column;gap:6px}
.k .big{font-size:34px;line-height:1.1;font-weight:650;letter-spacing:-.01em}
.k .big small{font-size:15px;font-weight:500;color:var(--ink2);margin-left:6px;letter-spacing:0}
.k p{margin:0;color:var(--ink2);font-size:15px}
.k .ev{font-size:13px;color:var(--ink2);border-top:1px solid var(--grid);padding-top:8px;margin-top:4px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;margin:0 0 14px;font-size:14px;color:var(--ink2)}
.legend span{display:inline-flex;align-items:center}
.legend i{display:inline-block;width:18px;height:0;border-top:2px solid;margin-right:8px;border-radius:2px}
.panel h3{margin-bottom:2px}.panel .cap{color:var(--ink2);font-size:14px;margin:0 0 14px}
.note{color:var(--ink2);font-size:13.5px;margin:12px 0 0}
.tag{display:inline-block;font-size:12px;padding:1px 8px;border-radius:999px;border:1px solid var(--axis);color:var(--ink2);margin-left:8px;vertical-align:middle}
/* columns */
.colplot{position:relative;height:230px;margin:10px 0 0 40px}
.gl{position:absolute;left:0;right:0;border-top:1px solid var(--grid)}
.gl span{position:absolute;left:-40px;top:-9px;width:34px;text-align:right;font-size:12px;color:var(--ink2)}
.cols{position:absolute;inset:0;display:grid;grid-template-columns:repeat(4,1fr)}
.colw{position:relative;display:flex;justify-content:center}
.bar{position:absolute;bottom:0;left:50%;margin-left:-12px;width:24px;background:var(--s1);border-radius:4px 4px 0 0}
.bar:hover,.bar:focus{outline:2px solid var(--ink);outline-offset:2px}
.barv{position:absolute;font-size:13px;font-weight:600;transform:translateX(-50%);left:50%;white-space:nowrap}
.thr{position:absolute;left:0;right:0;border-top:1px solid var(--ink2);z-index:2}
.thr span{position:absolute;right:0;top:-20px;font-size:12px;color:var(--ink2);background:var(--surface);padding-left:6px}
.cats{display:grid;grid-template-columns:repeat(4,1fr);margin:6px 0 0 40px;font-size:13px;text-align:center}
.cats b{display:block;font-weight:600}.cats em{font-style:normal;color:var(--ink2)}.cats .real{color:var(--good);font-weight:600}
/* dot plot */
.dp{font-size:14px}
.dp-row,.dp-head{display:grid;grid-template-columns:minmax(120px,180px) 1fr 66px 92px;gap:8px;align-items:center;padding:7px 0}
.dp-row{border-top:1px solid var(--grid)}
.dp-row:hover,.dp-row:focus{background:var(--wash);outline:none}
.dp-head{color:var(--ink2);font-size:12.5px;padding-bottom:6px}
.dp-name{display:flex;align-items:center}
.dp-track{position:relative;height:26px}
.dp-gl{position:absolute;top:0;bottom:0;border-left:1px solid var(--grid)}
.dp-w{position:absolute;top:12px;height:2px;border-radius:2px}
.dp-dot{position:absolute;top:5px;width:16px;height:16px;margin-left:-8px;border-radius:50%;box-shadow:0 0 0 2px var(--surface)}
.dp-val{position:absolute;top:3px;font-size:13px;font-weight:600;white-space:nowrap}
.dp-ticks{position:relative;height:16px}.dp-ticks span{position:absolute;transform:translateX(-50%);font-size:12px;color:var(--ink2)}
.dp-num{text-align:right;color:var(--ink2);font-variant-numeric:tabular-nums;font-size:13px}
.dp-head .dp-num{font-variant-numeric:normal}
@media (max-width:640px){.dp-row,.dp-head{grid-template-columns:96px 1fr 52px 70px;gap:6px;font-size:13px}}
.dp-row.base .dp-dot{background:var(--base)!important}.dp-row.base .dp-w{background:var(--base)!important}
/* line chart */
.lc{position:relative}.lc svg{display:block;width:100%}
.lc text{fill:var(--ink2);font:12px system-ui,-apple-system,"Segoe UI",sans-serif}
/* tables */
.tbl{width:100%;border-collapse:collapse;font-size:14px}
.tbl th,.tbl td{text-align:left;padding:9px 10px;border-top:1px solid var(--grid);vertical-align:top}
.tbl thead th{border-top:0;color:var(--ink2);font-weight:600;font-size:13px}
.tbl td.n{text-align:right;font-variant-numeric:tabular-nums}
.scroll{overflow-x:auto}
details{margin-top:12px}summary{cursor:pointer;color:var(--ink2);font-size:13.5px}
details .tbl{margin-top:8px;font-size:13px}
#tip{position:fixed;pointer-events:none;z-index:20;background:var(--surface);color:var(--ink);border:1px solid var(--axis);border-radius:8px;padding:8px 10px;
font-size:13px;box-shadow:0 4px 18px rgba(0,0,0,.18);max-width:300px;opacity:0;transition:opacity .08s}
#tip .t{color:var(--ink2);margin-bottom:4px}#tip .r{display:flex;gap:8px;align-items:center;margin-top:2px}
#tip .r b{font-weight:650}#tip .r i{display:inline-block;width:14px;border-top:2px solid;border-radius:2px;flex:none}
#tip .x{color:var(--ink2);margin-top:4px;font-size:12px}
ul.tight{margin:6px 0 0;padding-left:20px}ul.tight li{margin:4px 0}
.dec td:first-child{width:34%;font-weight:600}.dec td:nth-child(2){width:20%}
:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
</style>
</head>
<body>
<div class="wrap">

<h1>Which ML approach should you pick, and when?</h1>
<p class="lede">A four-way benchmark on real NYC taxi data: Vertex AI AutoML, BigQuery ML, AutoGluon and a hand-built scikit-learn workflow, on forecasting, regression and classification, from 10,000 up to 10 million rows. Vertex AI AutoML was run up to 1 million rows only, because a 10M run would have been very costly.</p>

<h2>Why we ran this</h2>
<div class="grid2" style="margin-top:14px">
  <div class="card">
    <h3>The question</h3>
    <p style="margin:6px 0 0">When you need a model on Google Cloud there are four routes: pay for managed AutoML (Vertex AI, about $21 per node-hour), use SQL-native ML (BigQuery ML), run an open-source AutoML library (AutoGluon), or build a gradient-boosting workflow by hand. The usual advice is that AutoML saves effort and matches hand-tuned models. We wanted evidence instead: <b>does paying for, or waiting on, AutoML actually buy accuracy, and how does the answer change as the data grows?</b></p>
  </div>
  <div class="card">
    <h3>Why the project exists</h3>
    <p style="margin:6px 0 0">To build hands-on, reproducible depth in classical ML, GCP services and MLOps, and then turn it into a decision guide others can use.</p>
    <ul class="tight" style="color:var(--ink2);font-size:15px">
      <li><b style="color:var(--ink)">Phase 1:</b> small synthetic data (<code>thelook_ecommerce</code>), plus a winner shipped through Vertex Pipelines with registry, serving and drift monitoring. Nothing separated the tools much, and cost did not buy accuracy (about $44 for two Vertex jobs against $0 for the hand-built model).</li>
      <li><b style="color:var(--ink)">Phase 2 (this page):</b> real NYC taxi data at scale, three tasks, and a statistical decision rule fixed before any result existed.</li>
    </ul>
  </div>
</div>
<div class="card" style="margin-top:16px">
  <h3>What was compared</h3>
  <div class="legend" style="margin:8px 0 6px">
    <span><i style="border-color:var(--s1)"></i>AutoGluon (open-source AutoML on a VM)</span>
    <span><i style="border-color:var(--s2)"></i>Hand-built ML (scikit-learn boosting, 6-config search)</span>
    <span><i style="border-color:var(--s3)"></i>Vertex AI AutoML (managed, 1 node-hour)</span>
    <span><i style="border-color:var(--s4)"></i>BigQuery ML (boosted trees / ARIMA_PLUS)</span>
  </div>
  <p class="note" style="margin-top:6px">Tasks: <b>regression</b> (trip duration), <b>classification</b> (tip under 20% of fare), <b>forecasting</b> (daily pickups for up to 95 taxi zones, 28-day horizon). Same training samples, same fixed test set (about 200,000 trips), same scorer. A difference counts as real only if the 95% paired-bootstrap interval excludes zero <i>and</i> the gain is at least 2%.</p>
</div>

<h2>Key findings</h2>
<p class="sub">What the data says about the question above. Each card names the evidence behind it.</p>
<div class="grid3">
  <div class="card k"><h3>Managed AutoML is strong on small data, then fades</h3><div class="big">$21.75<small>and about 2 hours per run</small></div>
    <p>Vertex beat the hand-built model at 10k and 100k rows and matched AutoGluon there, but at 1M it tied or trailed the hand-built model, and AutoGluon beat it by 5.3% on regression. Its forecaster was the weakest of the four at every size.</p>
    <div class="ev">Classification PR-AUC at 10k: Vertex 0.300, AutoGluon 0.292, hand-built 0.250.</div></div>
  <div class="card k"><h3>AutoML's edge is real but shrinks with data</h3><div class="big">17%<small>falls to 1%</small></div>
    <p>AutoGluon's lead over the hand-built model on classification drops from 16.9% at 10k rows to 1.0% at 10M. On regression, from 4.6% to 1.5%.</p>
    <div class="ev">Below the 2% threshold from 1M rows up, so we call it a tie.</div></div>
  <div class="card k"><h3>With little data or little time, use AutoGluon</h3><div class="big">+2.4 to 17%<small>at 10k to 100k rows</small></div>
    <p>Up to 100k rows it beat the hand-built model on both tasks by a real margin, for free and in minutes.</p>
    <div class="ev">Caveat: the hand-built model got only a 6-config search.</div></div>
  <div class="card k"><h3>At scale, the hand-built model is far cheaper to run</h3><div class="big">15 to 20×<small>faster at 1M rows</small></div>
    <p>62 s against 944 s for regression at 1M rows, and 2.6 GB against 16.6 GB of memory at 10M rows, for results within about 1.5%.</p>
    <div class="ev">AutoGluon at 10M rows would not fit a 16 GB laptop.</div></div>
  <div class="card k"><h3>For forecasting, AutoGluon wins clearly</h3><div class="big">−15%<small>error vs hand-built</small></div>
    <p>At 95 series AutoGluon's error is 14.8% below the hand-built model and 39% below a seasonal-naive forecast. Vertex's forecaster lost even to seasonal naive.</p>
    <div class="ev">WAPE 0.076 vs 0.090 (hand-built), 0.126 (naive), 0.143 (Vertex).</div></div>
  <div class="card k"><h3>BigQuery ML's cost is flat, and so is its accuracy</h3><div class="big">$5.44<small>at 10M rows; $4.11 at 10k</small></div>
    <p>Cost barely moved across 1,000 times more data, but accuracy stalled too: regression MAE 3.92 at 100k and 3.92 at 10M. At 10M it is 23.7% behind the hand-built model on regression and 8.8% on classification.</p>
    <div class="ev">Fixed 30 iterations; more iterations were not tested. Costs are list price.</div></div>
</div>

<h2>What to choose</h2>
<p class="sub">Conditional advice, not "X is best". Each row is backed by the paired tests in the evidence below.</p>
<div class="card scroll"><table class="tbl dec"><thead><tr><th>Your situation</th><th>Prefer</th><th>Why</th></tr></thead><tbody>
<tr><td>Tabular data, up to about 100k rows, little time to tune</td><td><i class="sw" style="background:var(--s1)"></i>AutoGluon</td><td>Real wins over the hand-built model at 10k and 100k rows on both tasks. No cloud bill.</td></tr>
<tr><td>Tabular data, 1M rows or more</td><td><i class="sw" style="background:var(--s2)"></i>Hand-built boosting, or <i class="sw" style="background:var(--s1)"></i>AutoGluon for the last 1%</td><td>Gaps are ties under the 2% rule, but the hand-built model needs a fraction of the time and memory.</td></tr>
<tr><td>Many daily time series with strong seasonality</td><td><i class="sw" style="background:var(--s1)"></i>AutoGluon time series</td><td>Best at 10, 30 and 95 series. Hand-built is second, and BigQuery ML ARIMA_PLUS is a cheap third (about $0.02).</td></tr>
<tr><td>Data in BigQuery, SQL-only team</td><td><i class="sw" style="background:var(--s4)"></i>BigQuery ML</td><td>Flat low cost, lowest tabular accuracy. Accept the accuracy trade.</td></tr>
<tr><td>You need managed endpoints, a registry, pipelines</td><td><i class="sw" style="background:var(--s3)"></i>Vertex AI, for the platform</td><td>Not for accuracy: at $21.75 a run it matched AutoGluon on small tabular data but trailed it at 1M and on forecasting. It beat the hand-built model at 10k and 100k rows only.</td></tr>
</tbody></table></div>

<h2>The evidence</h2>

<div class="panel card" style="margin-top:14px">
  <h3>Does AutoML's edge survive as data grows?</h3>
  <p class="cap">AutoGluon's lead over the hand-built model, by training size. A gain of 2% or more, with an interval that excludes zero, counts as real.</p>
  <div class="grid2">
    <div><h3 style="font-size:15px">Regression <span class="tag">lower MAE wins</span></h3><div id="gap-reg"></div></div>
    <div><h3 style="font-size:15px">Classification <span class="tag">higher PR-AUC wins</span></h3><div id="gap-clf"></div></div>
  </div>
  <div id="gap-tbl"></div>
</div>

<div class="panel card" style="margin-top:16px">
  <h3>Head-to-head at 1M rows</h3>
  <p class="cap">The one size where all four contenders ran on both tabular tasks. The dot is the result, the line its 95% interval from test-set resampling. Ranked best first.</p>
  <h3 style="font-size:15px;margin-top:6px">Regression: trip-duration error, MAE in minutes <span class="tag">lower is better</span></h3>
  <div id="h2h-reg" class="dp"></div>
  <h3 style="font-size:15px;margin-top:22px">Classification: low-tip detection, PR-AUC <span class="tag">higher is better</span></h3>
  <div id="h2h-clf" class="dp"></div>
  <p class="note">Vertex fits on 80% of the rows it is given (its own split); the others fit on 100%. Budgets differ by design: Vertex 1 node-hour, AutoGluon 15 min, BigQuery ML 30 iterations, hand-built a 6-config search. The AutoGluon best-quality preset is in the table views. AutoGluon's cost shown as VM only.</p>
</div>

<div class="panel card" style="margin-top:16px">
  <h3>Forecasting at 95 series</h3>
  <p class="cap">Daily pickups for 95 taxi zones, scored on the same three 28-day windows for every contender. Baselines in grey.</p>
  <h3 style="font-size:15px">WAPE <span class="tag">lower is better</span></h3>
  <div id="h2h-fc" class="dp"></div>
  <p class="note">Vertex's forecaster was trained once on data up to 2019-08-07; the others refit on history up to each window's start. That handicaps Vertex, but it was also the weakest on the first window, the one closest to its cutoff.</p>
</div>

<div class="panel card" style="margin-top:16px">
  <h3>Accuracy as data grows</h3>
  <p class="cap">Hover a chart for exact values and intervals. Lines stop where a contender was not run, usually because of cost.</p>
  <div class="legend" id="legend"></div>
  <div class="grid2">
    <div><h3 style="font-size:15px">Regression <span class="tag">MAE, lower is better</span></h3><div class="lc" id="lc-reg"></div></div>
    <div><h3 style="font-size:15px">Classification <span class="tag">PR-AUC, higher is better</span></h3><div class="lc" id="lc-clf"></div></div>
  </div>
  <div style="margin-top:20px;max-width:520px"><h3 style="font-size:15px">Forecasting <span class="tag">WAPE, lower is better</span></h3><div class="lc" id="lc-fc"></div></div>
  <p class="note">The mean-prediction baseline scores MAE 8.9 and the linear baseline 5.4, far off this scale, so they are left out of the plot. Vertex ran at 10k, 100k and 1M rows (both tabular tasks) and at 10, 30 and 95 series (forecasting), not at 10M rows.</p>
</div>

<div class="panel card" style="margin-top:16px">
  <h3>What it costs to run</h3>
  <p class="cap">Wall-clock time, memory and money per run at 1M and 10M training rows. Costs are estimates, not invoices (see the note under the table).</p>
  <div class="scroll"><!--__COSTTABLE__--></div>
</div>

<h2>How fair is this?</h2>
<div class="card">
  <p style="margin:0 0 6px">Verified identical across contenders: the training samples, the features, the 200,030-row and 199,890-row test sets, the scorer, and for forecasting the series and the three windows. Differences we could not remove:</p>
  <ul class="tight">
    <li><b>Vertex fits on 80% of the rows supplied</b> (its own 80/10/10 split).</li>
    <li><b>Budgets differ by design.</b> Read accuracy together with time and cost, never alone.</li>
    <li><b>Losses differ.</b> Vertex and AutoGluon optimise MAE and PR-AUC directly; BigQuery ML and the hand-built regression train on squared error.</li>
    <li><b>Vertex's forecaster is not refit per window</b> (see above).</li>
    <li><b>One real dataset, one run per cell.</b> Intervals capture test-sample noise, not run-to-run variation. A bigger tuning budget for the hand-built model could shrink AutoGluon's small-data lead; not tested.</li>
  </ul>
  <p class="note">Full write-up: <code>docs/guide.md</code>. Numbers: <code>results/study/scaling_tabular.csv</code>, <code>scaling_forecast.csv</code>, <code>paired_tests.csv</code> (80 paired tests). Total cost was about &#8377;24,000 (roughly $275) of Google Cloud trial credit across both phases, mostly Vertex AI training runs.</p>
</div>

</div>
<div id="tip" role="tooltip"></div>

<script>
const D = /*__DATA__*/null;
const $ = (id) => document.getElementById(id);
const COLOR = (k) => { const i = D.main.indexOf(k); return i >= 0 ? `var(--s${i + 1})` : 'var(--base)'; };
const tip = $('tip');

function h(tag, attrs, kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) { if (k === 'class') e.className = v; else if (k === 'text') e.textContent = v; else e.setAttribute(k, v); }
  for (const c of kids || []) e.append(c);
  return e;
}
function showTip(x, y, title, rows, extra) {
  tip.replaceChildren();
  if (title) tip.append(h('div', {class: 't', text: title}));
  for (const r of rows) {
    const row = h('div', {class: 'r'});
    if (r.color) row.append(h('i', {style: `border-color:${r.color}`}));
    row.append(h('b', {text: r.value}), h('span', {text: r.name}));
    tip.append(row);
  }
  if (extra) tip.append(h('div', {class: 'x', text: extra}));
  tip.style.opacity = 1;
  const w = tip.offsetWidth, hh = tip.offsetHeight;
  let nx = x + 14, ny = y + 14;
  if (nx + w > innerWidth - 8) nx = x - w - 14;
  if (ny + hh > innerHeight - 8) ny = y - hh - 14;
  tip.style.left = Math.max(8, nx) + 'px'; tip.style.top = Math.max(8, ny) + 'px';
}
const hideTip = () => { tip.style.opacity = 0; };

function niceTicks(min, max, n) {
  n = n || 5;
  const span = (max - min) || 1, step0 = span / (n - 1), mag = Math.pow(10, Math.floor(Math.log10(step0))), norm = step0 / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const lo = Math.floor(min / step + 1e-9) * step, hi = Math.ceil(max / step - 1e-9) * step, t = [];
  for (let v = lo; v <= hi + step / 2; v += step) t.push(+v.toFixed(10));
  return t;
}
const fmtN = (v, d) => v == null ? 'n/a' : v.toFixed(d);
function fmtTime(s) { return s == null ? '' : s < 120 ? Math.round(s) + ' s' : s < 7200 ? Math.round(s / 60) + ' min' : (s / 3600).toFixed(1) + ' h'; }
function fmtCost(c, key) { if (key === 'autogluon' || key === 'autogluon_best') return 'VM only'; if (c == null) return ''; if (c === 0) return '$0'; return '$' + (c < 1 ? c.toFixed(2) : c.toFixed(2)); }

function tableView(host, headers, rows) {
  const t = h('table', {class: 'tbl'}, [h('thead', {}, [h('tr', {}, headers.map((x) => h('th', {text: x})))]),
    h('tbody', {}, rows.map((r) => h('tr', {}, r.map((c, i) => h(i ? 'td' : 'th', i ? {class: 'n', text: c} : {scope: 'row', text: c})))))]);
  host.append(h('details', {}, [h('summary', {text: 'View as table'}), h('div', {class: 'scroll'}, [t])]));
}

/* ---------- legend ---------- */
(function () {
  const lg = $('legend');
  for (const k of D.main) { const s = h('span'); s.append(h('i', {style: `border-color:${COLOR(k)}`}), document.createTextNode(D.names[k])); lg.append(s); }
})();

/* ---------- gap columns ---------- */
function gapChart(id, gap, task) {
  const host = $(id);
  const max = Math.max(...gap.map((g) => g.gain), 2.5);
  const ticks = niceTicks(0, max, 4), top = ticks[ticks.length - 1];
  const plot = h('div', {class: 'colplot'});
  for (const t of ticks) { const g = h('div', {class: 'gl', style: `bottom:${t / top * 100}%`}); g.append(h('span', {text: t + '%'})); plot.append(g); }
  plot.append(h('div', {class: 'thr', style: `bottom:${2 / top * 100}%`}, [h('span', {text: '2% threshold'})]));
  const cols = h('div', {class: 'cols'});
  gap.forEach((g) => {
    const w = h('div', {class: 'colw'});
    const bar = h('div', {class: 'bar', tabindex: '0', style: `height:${Math.max(g.gain, 0) / top * 100}%`, 'aria-label': `${g.size}: AutoGluon ahead by ${g.gain.toFixed(1)}%`});
    const val = h('div', {class: 'barv', text: g.gain.toFixed(1) + '%', style: `bottom:calc(${Math.max(g.gain, 0) / top * 100}% + 4px)`});
    const verdict = g.real ? 'Real gain (interval excludes 0, gain at least 2%)' : 'Tie under the 2% rule';
    const on = (e) => { const r = bar.getBoundingClientRect(); showTip(e.clientX || r.right, e.clientY || r.top, `${g.size} rows, AutoGluon vs hand-built`, [{color: 'var(--s1)', value: g.gain.toFixed(1) + '%', name: 'lead in ' + (task === 'reg' ? 'MAE' : 'PR-AUC')}], verdict); };
    bar.addEventListener('pointermove', on); bar.addEventListener('focus', on); bar.addEventListener('pointerleave', hideTip); bar.addEventListener('blur', hideTip);
    w.append(bar, val); cols.append(w);
  });
  plot.append(cols);
  const cats = h('div', {class: 'cats'});
  gap.forEach((g) => cats.append(h('div', {}, [h('b', {text: g.size}), h('em', {class: g.real ? 'real' : '', text: g.real ? 'real' : 'tie'})])));
  host.append(plot, cats);
}
gapChart('gap-reg', D.reg.gap, 'reg'); gapChart('gap-clf', D.clf.gap, 'clf');
tableView($('gap-tbl'), ['Size', 'Regression lead', 'Interval on difference', 'Verdict', 'Classification lead', 'Interval on difference', 'Verdict'],
  D.reg.gap.map((g, i) => { const c = D.clf.gap[i];
    return [g.size, g.gain.toFixed(1) + '%', `${g.lo.toFixed(3)} to ${g.hi.toFixed(3)}`, g.real ? 'real' : 'tie', c.gain.toFixed(1) + '%', `${c.lo.toFixed(4)} to ${c.hi.toFixed(4)}`, c.real ? 'real' : 'tie']; }));

/* ---------- dot plots ---------- */
function dotPlot(id, rows, o) {
  const host = $(id);
  const vals = rows.flatMap((r) => [r.lo, r.hi]);
  const pad = (Math.max(...vals) - Math.min(...vals)) * 0.12 || 0.01;
  const ticks = niceTicks(Math.min(...vals) - pad, Math.max(...vals) + pad, 5);
  const d0 = ticks[0], d1 = ticks[ticks.length - 1], X = (v) => (v - d0) / (d1 - d0) * 100;
  const head = h('div', {class: 'dp-head'}, [h('span', {text: 'Contender'})]);
  const axis = h('div', {class: 'dp-ticks'});
  for (const t of ticks) axis.append(h('span', {style: `left:${X(t)}%`, text: t.toFixed(o.d)}));
  head.append(axis, h('span', {class: 'dp-num', text: o.timeHead || ''}), h('span', {class: 'dp-num', text: 'Cost'}));
  host.append(head);
  const sorted = rows.slice().sort((a, b) => o.higher ? b.v - a.v : a.v - b.v);
  const best = sorted[0];
  sorted.forEach((r) => {
    const base = !D.main.includes(r.key) && r.key !== 'autogluon_best';
    const row = h('div', {class: 'dp-row' + (base ? ' base' : ''), tabindex: '0'});
    const name = h('div', {class: 'dp-name'}); name.append(h('i', {class: 'sw', style: `background:${COLOR(r.key === 'autogluon_best' ? 'autogluon' : r.key)}`}), document.createTextNode(D.names[r.key]));
    const track = h('div', {class: 'dp-track'});
    for (const t of ticks) track.append(h('div', {class: 'dp-gl', style: `left:${X(t)}%`}));
    const c = COLOR(r.key === 'autogluon_best' ? 'autogluon' : r.key);
    track.append(h('div', {class: 'dp-w', style: `left:${X(r.lo)}%;width:${Math.max(X(r.hi) - X(r.lo), 0.4)}%;background:${c}`}));
    track.append(h('div', {class: 'dp-dot', style: `left:${X(r.v)}%;background:${c}`}));
    const right = X(r.hi) < 78;
    track.append(h('div', {class: 'dp-val', text: r.v.toFixed(o.d), style: right ? `left:calc(${X(r.hi)}% + 12px)` : `right:calc(${100 - X(r.lo)}% + 12px)`}));
    row.append(name, track, h('div', {class: 'dp-num', text: fmtTime(r.seconds)}), h('div', {class: 'dp-num', text: fmtCost(r.cost, r.key)}));
    const verdicts = D.verdicts[o.task] || [];
    const on = (e) => {
      const rect = row.getBoundingClientRect();
      const vs = verdicts.filter((v) => (v.a === r.key && v.b === best.key) || (v.b === r.key && v.a === best.key))[0];
      showTip(e.clientX || rect.right, e.clientY || rect.top, D.names[r.key],
        [{color: c, value: r.v.toFixed(o.d + 1), name: o.metric}, {value: `${r.lo.toFixed(o.d + 1)} to ${r.hi.toFixed(o.d + 1)}`, name: '95% interval'}],
        r.key === best.key ? 'Best in this chart' : (vs ? `Vs ${D.names[best.key]}: ${vs.verdict.replace(r.key, D.names[r.key]).replace(best.key, D.names[best.key])}` : ''));
    };
    row.addEventListener('pointermove', on); row.addEventListener('focus', on); row.addEventListener('pointerleave', hideTip); row.addEventListener('blur', hideTip);
    host.append(row);
  });
  host.parentNode.insertBefore(h('div', {id: id + '-tbl'}), host.nextSibling);
  tableView($(id + '-tbl'), ['Contender', o.metric, 'Interval low', 'Interval high', o.timeHead || 'Time', 'Cost'],
    sorted.map((r) => [D.names[r.key], r.v.toFixed(o.d + 1), r.lo.toFixed(o.d + 1), r.hi.toFixed(o.d + 1), fmtTime(r.seconds) || 'n/a', fmtCost(r.cost, r.key) || 'n/a']));
}
dotPlot('h2h-reg', D.reg.h2h, {d: 2, metric: 'MAE (min)', higher: false, task: 'reg', timeHead: 'Time'});
dotPlot('h2h-clf', D.clf.h2h, {d: 3, metric: 'PR-AUC', higher: true, task: 'clf', timeHead: 'Time'});
dotPlot('h2h-fc', D.fc.h2h, {d: 3, metric: 'WAPE', higher: false, task: 'fc', timeHead: ''});

/* ---------- line charts ---------- */
function lineChart(id, curves, xLabels, o) {
  const host = $(id);
  const draw = () => {
    host.querySelectorAll('svg').forEach((s) => s.remove());
    const W = Math.max(host.clientWidth, 280), H = 280, m = {l: 50, r: 14, t: 14, b: 34};
    const pw = W - m.l - m.r, ph = H - m.t - m.b, n = xLabels.length;
    const all = D.main.flatMap((k) => curves[k].filter(Boolean).flatMap((p) => [p.v]));
    const span = (Math.max(...all) - Math.min(...all)) || 1;
    const ticks = niceTicks(Math.min(...all) - span * 0.1, Math.max(...all) + span * 0.1, 5);
    const y0 = ticks[0], y1 = ticks[ticks.length - 1];
    const X = (i) => m.l + (i + 0.5) * pw / n, Y = (v) => m.t + ph - (v - y0) / (y1 - y0) * ph;
    const NS = 'http://www.w3.org/2000/svg';
    const el = (t, a) => { const e = document.createElementNS(NS, t); for (const [k, v] of Object.entries(a || {})) e.setAttribute(k, v); return e; };
    const svg = el('svg', {viewBox: `0 0 ${W} ${H}`, height: H, role: 'img', 'aria-label': o.label});
    for (const t of ticks) {
      svg.append(el('line', {x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), stroke: 'var(--grid)', 'stroke-width': 1}));
      const tx = el('text', {x: m.l - 8, y: Y(t) + 4, 'text-anchor': 'end'}); tx.textContent = t.toFixed(o.d); svg.append(tx);
    }
    svg.append(el('line', {x1: m.l, x2: W - m.r, y1: m.t + ph, y2: m.t + ph, stroke: 'var(--axis)', 'stroke-width': 1}));
    xLabels.forEach((l, i) => { const tx = el('text', {x: X(i), y: H - 10, 'text-anchor': 'middle'}); tx.textContent = l; svg.append(tx); });
    for (const k of D.main) {
      const pts = curves[k].map((p, i) => p ? [X(i), Y(p.v)] : null);
      let seg = [];
      const flush = () => { if (seg.length > 1) svg.append(el('path', {d: 'M' + seg.map((p) => p.join(',')).join('L'), fill: 'none', stroke: COLOR(k), 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round'})); seg = []; };
      pts.forEach((p) => { if (p) seg.push(p); else flush(); }); flush();
    }
    for (const k of D.main) curves[k].forEach((p, i) => { if (p) svg.append(el('circle', {cx: X(i), cy: Y(p.v), r: 4.5, fill: COLOR(k), stroke: 'var(--surface)', 'stroke-width': 2})); });
    const cross = el('line', {y1: m.t, y2: m.t + ph, stroke: 'var(--ink2)', 'stroke-width': 1, opacity: 0}); svg.append(cross);
    const hit = el('rect', {x: m.l, y: m.t, width: pw, height: ph, fill: 'transparent', tabindex: 0});
    const at = (e) => {
      const r = svg.getBoundingClientRect(); const i = Math.max(0, Math.min(n - 1, Math.floor((e.clientX - r.left - m.l) / (pw / n))));
      cross.setAttribute('x1', X(i)); cross.setAttribute('x2', X(i)); cross.setAttribute('opacity', 1);
      const rows = D.main.filter((k) => curves[k][i]).map((k) => ({k, p: curves[k][i]})).sort((a, b) => o.higher ? b.p.v - a.p.v : a.p.v - b.p.v)
        .map(({k, p}) => ({color: COLOR(k), value: p.v.toFixed(o.d + 1), name: `${D.names[k]} (${p.lo.toFixed(o.d + 1)} to ${p.hi.toFixed(o.d + 1)})`}));
      showTip(e.clientX, e.clientY, xLabels[i] + (o.suffix || ''), rows, 'Best first. Brackets: 95% interval.');
    };
    hit.addEventListener('pointermove', at); hit.addEventListener('pointerleave', () => { cross.setAttribute('opacity', 0); hideTip(); });
    svg.append(hit); host.append(svg);
  };
  draw();
  new ResizeObserver(draw).observe(host);
  const holder = h('div', {id: id + '-tbl'}); host.parentNode.append(holder);
  tableView(holder, ['Contender', ...xLabels], D.main.map((k) => [D.names[k], ...curves[k].map((p) => p ? p.v.toFixed(o.d + 1) : 'not run')]));
}
lineChart('lc-reg', D.reg.curves, D.sizes, {d: 2, higher: false, label: 'Regression MAE by training size', suffix: ' rows'});
lineChart('lc-clf', D.clf.curves, D.sizes, {d: 3, higher: true, label: 'Classification PR-AUC by training size', suffix: ' rows'});
lineChart('lc-fc', D.fc.curves, D.fc.x, {d: 3, higher: false, label: 'Forecasting WAPE by number of series'});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    write()
