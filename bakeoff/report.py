"""Builds results/report.html (self-contained, light/dark) and docs/results.md from the result files.

    uv run python -m bakeoff.report
"""
import html
import math

import pandas as pd

from .config import RESULTS_DIR, ROOT
from .leaderboard import DISPLAY, REFERENCE
from .scorecard import A_METRICS, B_METRICS, CONTENDERS, REFERENCE_A, REFERENCE_B, SHORT

SLOT = {"vertex_automl": 1, "bqml": 2, "autogluon": 3, "autogluon_bq": 3, "traditional_ml": 4, "pipeline_champion": 5}
BASELINES = {"mean_28", "snaive_7", "logreg_raw", "logreg_log"}

CSS = """
:root{color-scheme:light;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e6e6e6;--base:#9a9a9a;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){color-scheme:dark;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;
--grid:#333;--base:#777;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b}}
:root[data-theme=dark]{color-scheme:dark;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#333;--base:#777;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b}
body{background:var(--surface);color:var(--ink);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:820px;padding:16px}
h1{font-size:24px;margin:8px 0}h2{font-size:18px;margin:36px 0 4px}p.sub{color:var(--ink2);margin:0 0 10px}
svg{width:100%;height:auto;display:block}svg text{fill:var(--ink);font-size:12px}svg .m{fill:var(--ink2)}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}th,td{padding:4px 8px;border-bottom:1px solid var(--grid);text-align:right}
th:first-child,td:first-child{text-align:left}details{margin:6px 0}summary{cursor:pointer;color:var(--ink2);font-size:13px}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:var(--ink2);margin:4px 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:6px 22px}
.panel{margin:0}.panel figcaption{font-size:13px;margin:10px 0 0}.panel figcaption span{color:var(--ink2)}
td.best{font-weight:700}td small{color:var(--ink2);font-weight:400}
.note{border-left:3px solid var(--grid);padding:2px 12px;color:var(--ink2);font-size:13px}
"""


def _fill(model: str) -> str:
    return f"var(--s{SLOT[model]})" if model in SLOT else "var(--base)"


def _legend(models: list[str]) -> str:
    items = "".join(f'<span><i style="background:{_fill(m)}"></i>{html.escape(DISPLAY.get(m, m))}</span>'
                    for m in models)
    return f'<div class="legend">{items}</div>'


def _stack_labels(items: list[dict], min_gap: float = 13.0) -> None:
    """Nudge label y-positions (in place, key 'ly') so labels that sit close in x never overlap."""
    placed: list[dict] = []
    for it in sorted(items, key=lambda d: d["y"]):
        it["ly"] = it["y"]
        moved = True
        while moved:
            moved = False
            for o in placed:
                if it["x0"] < o["x1"] and o["x0"] < it["x1"] and abs(it["ly"] - o["ly"]) < min_gap:
                    it["ly"] = o["ly"] + min_gap
                    moved = True
        placed.append(it)


def bar_chart(rows: list[dict], xlabel: str, fmt: str = "{:.3f}", ref: float | None = None,
              ref_label: str = "") -> str:
    """rows: model, value, lo, hi. Horizontal bars, CI whiskers, direct value labels."""
    left, w, bh, gap, top = 280, 800, 20, 10, 24
    xmax = max(r["hi"] if r.get("hi") == r.get("hi") and r.get("hi") is not None else r["value"] for r in rows) * 1.12
    sx = lambda v: left + (w - left - 70) * v / xmax
    h = top + len(rows) * (bh + gap) + 52
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(xlabel)}">']
    for t in range(5):
        v = xmax * t / 4
        out.append(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{top}" y2="{h - 46}" stroke="var(--grid)"/>'
                   f'<text class="m" x="{sx(v):.1f}" y="{h - 30}" text-anchor="middle">{v:.2f}</text>')
    for i, r in enumerate(rows):
        y = top + i * (bh + gap)
        name = html.escape(r.get("label") or DISPLAY.get(r["model"], r["model"]))
        tip = f'{name}: {fmt.format(r["value"])}' + (f' (95% CI {fmt.format(r["lo"])} to {fmt.format(r["hi"])})'
                                                  if r.get("lo") is not None else "")
        out.append(f'<g><title>{tip}</title><text x="{left - 8}" y="{y + 14}" text-anchor="end">{name}</text>'
                   f'<rect x="{left}" y="{y}" width="{max(sx(r["value"]) - left, 1):.1f}" height="{bh}" rx="4" '
                   f'fill="{_fill(r["model"])}"/>')
        end = sx(r["value"])
        if r.get("lo") is not None and r["lo"] == r["lo"]:
            out.append(f'<line x1="{sx(r["lo"]):.1f}" x2="{sx(r["hi"]):.1f}" y1="{y + bh / 2}" y2="{y + bh / 2}" '
                       f'stroke="var(--ink)" stroke-width="1.5"/>')
            end = sx(r["hi"])
        out.append(f'<text x="{end + 6:.1f}" y="{y + 14}">{fmt.format(r["value"])}</text></g>')
    if ref is not None:
        out.append(f'<line x1="{sx(ref):.1f}" x2="{sx(ref):.1f}" y1="{top - 6}" y2="{h - 46}" stroke="var(--ink2)" '
                   f'stroke-dasharray="4 3"/><text class="m" x="{sx(ref) + 4:.1f}" y="{top - 9}">{html.escape(ref_label)}</text>')
    out.append(f'<text class="m" x="{left}" y="{h - 6}">{html.escape(xlabel)}</text></svg>')
    return "".join(out)


def scatter_cost(points: list[dict]) -> str:
    """x = est. cloud cost (log, $0 plotted at the left edge), y = WAPE. Every point is directly labelled."""
    w, h, l, b, t, r = 760, 300, 60, 40, 14, 120
    xs_min, xs_max = 0.005, 100
    sx = lambda c: l + (w - l - r) * (math.log10(max(c, xs_min)) - math.log10(xs_min)) / (math.log10(xs_max) - math.log10(xs_min))
    ys = [p["y"] for p in points]
    ymin, ymax = min(ys) * 0.92, max(ys) * 1.06
    sy = lambda v: t + (h - t - b) * (1 - (v - ymin) / (ymax - ymin))
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Cost versus error">']
    for c, lab in [(0.005, "$0"), (0.1, "$0.1"), (1, "$1"), (10, "$10"), (100, "$100")]:
        out.append(f'<line x1="{sx(c):.1f}" x2="{sx(c):.1f}" y1="{t}" y2="{h - b}" stroke="var(--grid)"/>'
                   f'<text class="m" x="{sx(c):.1f}" y="{h - b + 16}" text-anchor="middle">{lab}</text>')
    for k in range(5):
        v = ymin + (ymax - ymin) * k / 4
        out.append(f'<text class="m" x="{l - 8}" y="{sy(v) + 4:.1f}" text-anchor="end">{v:.2f}</text>')
    items = []
    for p in points:
        label = DISPLAY.get(p["model"], p["model"])
        x, y = sx(p["x"]), sy(p["y"])
        items.append({"p": p, "label": label, "px": x, "py": y, "x0": x + 10, "x1": x + 10 + 6.6 * len(label), "y": y})
    _stack_labels(items)
    for it in items:
        p, name = it["p"], html.escape(it["label"])
        out.append(f'<g><title>{name}: WAPE {p["y"]:.3f}, est. cost ${p["x"]:.2f}</title>'
                   f'<circle cx="{it["px"]:.1f}" cy="{it["py"]:.1f}" r="6" fill="{_fill(p["model"])}" stroke="var(--surface)" stroke-width="2"/>'
                   f'<text x="{it["px"] + 10:.1f}" y="{it["ly"] + 4:.1f}">{name}</text></g>')
    out.append(f'<text class="m" x="{l}" y="{h - 4}">Estimated cloud cost for Task A (USD, log scale; local runs plotted at $0)</text>'
               f'<text class="m" x="4" y="12">WAPE (lower is better)</text></svg>')
    return "".join(out)


def mini_bars(rows: list[dict], fmt: str = "{:.3f}", ref: float | None = None, ref_label: str = "",
              xmax: float | None = None) -> str:
    """Small horizontal bar panel: rows have model, value, optional lo/hi/suffix. Direct value labels."""
    left, w, bh, gap, top = 112, 380, 18, 8, 22
    top_val = max((r["hi"] if r.get("hi") is not None and r["hi"] == r["hi"] else r["value"]) for r in rows)
    xmax = xmax or max(top_val, ref or 0) * 1.22
    sx = lambda v: left + (w - left - 66) * v / xmax
    h = top + len(rows) * (bh + gap) + 6
    out = [f'<svg viewBox="0 0 {w} {h}" role="img">', f'<line x1="{left}" x2="{left}" y1="{top - 4}" y2="{h - 6}" stroke="var(--grid)"/>']
    for i, r in enumerate(rows):
        y = top + i * (bh + gap)
        name = html.escape(SHORT.get(r["model"], r["model"]))
        tip = f'{name}: {fmt.format(r["value"])}' + (f' (95% CI {fmt.format(r["lo"])} to {fmt.format(r["hi"])})'
                                                  if r.get("lo") is not None and r["lo"] == r["lo"] else "")
        out.append(f'<g><title>{tip}</title><text x="{left - 6}" y="{y + 13}" text-anchor="end">{name}</text>'
                   f'<rect x="{left}" y="{y}" width="{max(sx(r["value"]) - left, 1):.1f}" height="{bh}" rx="3" fill="{_fill(r["model"])}"/>')
        end = sx(r["value"])
        if r.get("lo") is not None and r["lo"] == r["lo"]:
            out.append(f'<line x1="{sx(r["lo"]):.1f}" x2="{sx(r["hi"]):.1f}" y1="{y + bh / 2}" y2="{y + bh / 2}" stroke="var(--ink)" stroke-width="1.3"/>')
            end = sx(r["hi"])
        out.append(f'<text x="{end + 5:.1f}" y="{y + 13}">{fmt.format(r["value"])}{html.escape(r.get("suffix", ""))}</text></g>')
    if ref is not None:
        out.append(f'<line x1="{sx(ref):.1f}" x2="{sx(ref):.1f}" y1="{top - 4}" y2="{h - 6}" stroke="var(--ink2)" stroke-dasharray="4 3"/>'
                   f'<text class="m" x="{sx(ref) + 3:.1f}" y="{top - 8}">{html.escape(ref_label)}</text>')
    out.append("</svg>")
    return "".join(out)


def _sorted_rows(df: pd.DataFrame, key: str, better: str) -> list[dict]:
    d = df[(df["metric"] == key) & df["model"].isin(CONTENDERS) & df["value"].notna()]
    if better == "target80":
        d = d.assign(_k=(d["value"] - 0.8).abs())
        d = d.sort_values("_k")
    else:
        d = d.sort_values("value", ascending=(better == "lower"))
    return [{"model": r.model, "value": r.value, "lo": None if pd.isna(r.lo) else r.lo, "hi": None if pd.isna(r.hi) else r.hi,
             "suffix": (" under" if r.signed < 0 else " over") if key == "abs_bias" and pd.notna(r.signed) else ""}
            for r in d.itertuples()]


def metric_panels(df: pd.DataFrame, metrics: list, ref_model: str) -> str:
    out = ['<div class="grid">']
    for key, label, better in metrics:
        rows = _sorted_rows(df, key, better)
        if not rows:
            continue
        ref = df[(df["metric"] == key) & (df["model"] == ref_model)]["value"]
        ref_v = None if ref.empty or pd.isna(ref.iloc[0]) else float(ref.iloc[0])
        hint = {"lower": "lower is better", "higher": "higher is better", "target80": "closer to 80% is better"}[better]
        missing = [SHORT[m] for m in CONTENDERS if m not in {r["model"] for r in rows}]
        note = f" (no data: {', '.join(missing)})" if missing else ""
        kw = {"ref": ref_v, "ref_label": SHORT[ref_model]}
        if better == "target80":
            kw = {"ref": 0.8, "ref_label": "target 80%"}
        fmt = "{:.0%}" if better == "target80" else "{:.3f}"
        out.append(f'<figure class="panel"><figcaption><b>{html.escape(label)}</b> <span>{hint}{html.escape(note)}</span></figcaption>'
                   f'{mini_bars(rows, fmt, **kw)}</figure>')
    out.append("</div>")
    return "".join(out)


def metric_table(df: pd.DataFrame, metrics: list, ref_model: str, extra: list | None = None) -> str:
    cols = [*CONTENDERS, ref_model]
    head = "<th>Metric</th>" + "".join(f"<th>{html.escape(SHORT[m])}</th>" for m in cols)
    body = ""
    for key, label, better in [*metrics, *(extra or [])]:
        sub = df[df["metric"] == key].set_index("model")
        vals = {m: sub.loc[m, "value"] for m in CONTENDERS if m in sub.index and pd.notna(sub.loc[m, "value"])}
        if not vals:
            continue
        if better == "target80":
            best = min(vals, key=lambda m, v=vals: abs(v[m] - 0.8))
        elif better == "lower":
            best = min(vals, key=vals.get)
        else:
            best = max(vals, key=vals.get)
        cells = ""
        for m in cols:
            if m not in sub.index or pd.isna(sub.loc[m, "value"]):
                cells += "<td>n/a</td>"
                continue
            v, lo, hi = sub.loc[m, "value"], sub.loc[m, "lo"], sub.loc[m, "hi"]
            txt = f"{v:.0%}" if better == "target80" else (f"{v:.0f}" if key == "beats_ref" else f"{v:.3f}")
            ci = "" if pd.isna(lo) else f"<br><small>{lo:.3f} to {hi:.3f}</small>"
            cells += f'<td class="{"best" if m == best else ""}">{txt}{ci}</td>'
        body += f"<tr><td>{html.escape(label)}</td>{cells}</tr>"
    return f"<table><tr>{head}</tr>{body}</table>"


def ops_table_html(ops: pd.DataFrame) -> str:
    cols = ["Where it runs", "You engineer features?", "Prediction intervals", "Explainability",
            "Time A / B (min)", "Est. cost A / B (USD)"]
    head = "<th>Contender</th>" + "".join(f"<th>{c}</th>" for c in cols)
    body = ""
    for r in ops.itertuples():
        body += (f"<tr><td>{html.escape(SHORT[r.model])}</td><td>{html.escape(r.runs_on)}</td><td>{html.escape(r.you_engineer_features)}</td>"
                 f"<td>{html.escape(r.intervals)}</td><td>{html.escape(r.explainability)}</td>"
                 f"<td>{r.minutes_A:.1f} / {r.minutes_B:.1f}</td><td>${r.cost_A:.2f} / ${r.cost_B:.2f}</td></tr>")
    return f"<table><tr>{head}</tr>{body}</table>"


def table(df: pd.DataFrame, fmts: dict[str, str] | None = None) -> str:
    fmts = fmts or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = ""
    for _, row in df.iterrows():
        cells = ""
        for c in df.columns:
            v = row[c]
            cells += "<td>" + (fmts.get(c, "{}").format(v) if pd.notna(v) else "n/a") + "</td>"
        body += f"<tr>{cells}</tr>"
    return f"<table><tr>{head}</tr>{body}</table>"


def build() -> tuple[str, str]:
    a = pd.read_csv(RESULTS_DIR / "leaderboard_a.csv")
    b = pd.read_csv(RESULTS_DIR / "leaderboard_b.csv")
    cost = pd.read_csv(RESULTS_DIR / "cost.csv")
    imp = pd.read_csv(RESULTS_DIR / "explain_task_b.csv")
    seg = pd.read_csv(RESULTS_DIR / "segments_task_b.csv")
    base_rate = float(b["base_rate"].iloc[0])
    sc_a = pd.read_csv(RESULTS_DIR / "scorecard_a.csv")
    sc_b = pd.read_csv(RESULTS_DIR / "scorecard_b.csv")
    sc_ops = pd.read_csv(RESULTS_DIR / "scorecard_ops.csv")

    cost_a = cost[cost["task"] == "A"].groupby("contender")["est_cost_usd"].sum()
    a_rows = [{"model": r.model, "value": r.wape_regular, "lo": r.wape_ci_lo, "hi": r.wape_ci_hi}
              for r in a.itertuples()]
    b_rows = [{"model": r.model, "value": r.pr_auc, "lo": r.pr_auc_lo, "hi": r.pr_auc_hi} for r in b.itertuples()]
    pts = [{"model": r.model, "x": float(cost_a.get(r.model, 0.0)), "y": r.wape_regular} for r in a.itertuples()]
    models_a = [m for m in a["model"] if m not in BASELINES]
    models_b = [m for m in b["model"] if m not in BASELINES]
    top_a, top_b = a.iloc[0], b.iloc[0]
    imp_rows = [{"model": "pipeline_champion", "label": r.feature, "value": max(float(r.hist_gb_perm_pr_auc_drop), 0.0)}
                for r in imp.head(6).itertuples()]
    ref_row = a[a["model"] == REFERENCE].iloc[0]

    a_tbl = a.assign(model=a["model"].map(lambda m: DISPLAY.get(m, m)))[
        ["model", "wape_regular", "wape_ci_lo", "wape_ci_hi", "delta_vs_ref", "wape_dense", "wape_intermittent",
         "pooled_bias", "coverage80"]]
    b_tbl = b.assign(model=b["model"].map(lambda m: DISPLAY.get(m, m)))[
        ["model", "pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "lift_top10", "brier", "mean_predicted"]]
    cost_tbl = cost.assign(contender=cost["contender"].map(lambda m: DISPLAY.get(m, m)),
                           wall_minutes=cost["wall_seconds"] / 60)[["contender", "task", "wall_minutes", "est_cost_usd"]]

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AutoML Bake-off Results</title><style>{CSS}</style></head><body>
<h1>AutoML bake-off: results</h1>
<p class="sub">Four AutoML approaches on synthetic <code>thelook_ecommerce</code> data. Same splits, same metrics, same code scoring every contender.</p>
<p class="note">Synthetic data generated by Google: these results demonstrate method and tooling, not real retail behaviour.</p>

<h2>Task A: 28-day category demand forecast</h2>
<p class="sub">Pooled WAPE averaged over three backtest windows, lower is better. Whiskers: 95% bootstrap interval over categories.
Best: <b>{html.escape(DISPLAY.get(top_a["model"], top_a["model"]))}</b> at {top_a["wape_regular"]:.3f}; the plain 28-day mean scores {ref_row["wape_regular"]:.3f}.</p>
{_legend(models_a + ["mean_28"])}{bar_chart(a_rows, "WAPE (lower is better)")}
<details><summary>Data table</summary>{table(a_tbl, {c: "{:.3f}" for c in a_tbl.columns if c != "model"})}</details>

<h2>Task B: repeat purchase within 90 days</h2>
<p class="sub">PR-AUC on the test set, higher is better; dashed line is a random model ({base_rate:.3f}, the test base rate).
Best: <b>{html.escape(DISPLAY.get(top_b["model"], top_b["model"]))}</b> at {top_b["pr_auc"]:.3f}.</p>
{_legend(models_b + ["logreg_log"])}{bar_chart(b_rows, "PR-AUC (higher is better)", ref=base_rate, ref_label="random")}
<details><summary>Data table</summary>{table(b_tbl, {c: "{:.3f}" for c in b_tbl.columns if c != "model"})}</details>

<h2>Cost versus accuracy (Task A)</h2>
<p class="sub">Estimated cloud spend against error. A tool that costs 1,000 times more has to be that much better to justify it.</p>
{_legend([m for m in models_a if m in SLOT] + ["mean_28"])}{scatter_cost(pts)}
<details><summary>Cost and time for every run</summary>{table(cost_tbl, {"wall_minutes": "{:.1f}", "est_cost_usd": "${:.2f}"})}</details>

<h2>Scorecard: more ways to judge the four contenders</h2>
<p class="sub">One number never tells the whole story. These panels compare Vertex AutoML, BigQuery ML, AutoGluon and traditional ML on error size, bias, uncertainty, probability quality and practical targeting. Dashed line = the simple reference baseline. Whiskers = 95% bootstrap intervals.</p>
{_legend(CONTENDERS)}
<p class="note">Read the intervals before calling a winner: where whiskers overlap, the difference is within noise. Task A figures pool the three backtest windows (sum of errors over sum of demand), so they can differ in the third decimal from the headline chart above, which averages per-window scores. Task B calibration measures (log loss, Brier, ECE) are distorted by drift: the repeat rate rose from about 6% in training to 17.5% in the test period, so models trained on the past under-predict.</p>

<h3>Task A: demand forecasting</h3>
{metric_panels(sc_a, A_METRICS, REFERENCE_A)}
<details><summary>Table: Task A scorecard (bold = best point estimate among the four)</summary>{metric_table(sc_a, A_METRICS, REFERENCE_A, [("beats_ref", "Categories better than the 28-day mean (of 26)", "higher"), ("window_std", "WAPE spread across the 3 windows (std)", "lower")])}</details>

<h3>Task B: repeat purchase</h3>
{metric_panels(sc_b, B_METRICS, REFERENCE_B)}
<details><summary>Table: Task B scorecard (bold = best point estimate among the four)</summary>{metric_table(sc_b, B_METRICS, REFERENCE_B)}</details>

<h3>Operations: what each one is like to use</h3>
<p class="sub">Facts about this project's setup, not rankings. Time and cost are measured from the run ledger; Vertex cost is charged at the 1-node-hour training cap.</p>
{ops_table_html(sc_ops)}

<h2>What drives repeat purchase</h2>
<p class="sub">Permutation importance: drop in PR-AUC when the feature is shuffled. One feature carries almost all the signal.</p>
{bar_chart(imp_rows, "PR-AUC drop when shuffled (HistGB champion recipe)")}
<details><summary>Data table</summary>{table(imp.head(10), {c: "{:.4f}" for c in imp.columns if c != "feature"})}</details>
<p class="sub">Calibration by days since signup (test set): the model under-predicts newer signups, a symptom of the drift described in the notes.</p>
{table(seg[["segment", "n", "actual", "predicted"]], {"actual": "{:.3f}", "predicted": "{:.3f}"})}
</body></html>"""

    md = ["# Results (generated by `bakeoff.report`)", "",
          "## Task A: pooled WAPE, mean of W1-W3 (lower is better)", "",
          "| Model | WAPE | 95% CI | vs 28-day mean | 80% interval coverage |", "|---|---|---|---|---|"]
    for r in a.itertuples():
        cov = "n/a" if r.coverage80 != r.coverage80 else f"{r.coverage80:.0%}"
        md.append(f"| {DISPLAY.get(r.model, r.model)} | {r.wape_regular:.3f} | {r.wape_ci_lo:.3f} to {r.wape_ci_hi:.3f} | "
                  f"{r.delta_vs_ref:+.3f} | {cov} |")
    md += ["", f"## Task B: test-set PR-AUC (higher is better; random = {base_rate:.3f})", "",
           "| Model | PR-AUC | 95% CI | ROC-AUC | Lift@10% |", "|---|---|---|---|---|"]
    for r in b.itertuples():
        md.append(f"| {DISPLAY.get(r.model, r.model)} | {r.pr_auc:.3f} | {r.pr_auc_lo:.3f} to {r.pr_auc_hi:.3f} | {r.roc_auc:.3f} | {r.lift_top10:.2f}x |")
    md += ["", "## Estimated cost per run", "", "| Contender | Task | Minutes | Est. USD |", "|---|---|---|---|"]
    for r in cost_tbl.itertuples():
        md.append(f"| {r.contender} | {r.task} | {r.wall_minutes:.1f} | ${r.est_cost_usd:.2f} |")
    def md_table(df: pd.DataFrame, metrics: list, ref_model: str, extra: list | None = None) -> list[str]:
        cols = [*CONTENDERS, ref_model]
        out = ["| Metric | " + " | ".join(SHORT[c] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for key, label, better in [*metrics, *(extra or [])]:
            sub = df[df["metric"] == key].set_index("model")
            vals = {m: sub.loc[m, "value"] for m in CONTENDERS if m in sub.index and pd.notna(sub.loc[m, "value"])}
            if not vals:
                continue
            if better == "target80":
                best = min(vals, key=lambda m, v=vals: abs(v[m] - 0.8))
            elif better == "lower":
                best = min(vals, key=vals.get)
            else:
                best = max(vals, key=vals.get)
            cells = []
            for m in cols:
                if m not in sub.index or pd.isna(sub.loc[m, "value"]):
                    cells.append("n/a")
                    continue
                v = sub.loc[m, "value"]
                txt = f"{v:.0%}" if better == "target80" else (f"{v:.0f}" if key == "beats_ref" else f"{v:.3f}")
                cells.append(f"**{txt}**" if m == best else txt)
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        return out

    md += ["", "## Scorecard: more ways to judge the four contenders", "",
           ("Bold = best point estimate among the four contenders. Intervals are in `results/report.html`; where they overlap, "
            "the difference is within noise. Task A pools the three backtest windows, so values can differ in the third decimal "
            "from the table above. Task B calibration measures are distorted by drift (repeat rate about 6% in training, 17.5% in test)."), "",
           "### Task A: demand forecasting", ""]
    md += md_table(sc_a, A_METRICS, REFERENCE_A, [("beats_ref", "Categories better than the 28-day mean (of 26)", "higher"),
                                                  ("window_std", "WAPE spread across the 3 windows (std)", "lower")])
    md += ["", "### Task B: repeat purchase", ""] + md_table(sc_b, B_METRICS, REFERENCE_B)
    md += ["", "### Operations (facts about this project's setup, not rankings)", "",
           "| Contender | Where it runs | You engineer features? | Prediction intervals | Explainability | Time A / B (min) | Est. cost A / B |",
           "|---|---|---|---|---|---|---|"]
    for r in sc_ops.itertuples():
        md.append(f"| {SHORT[r.model]} | {r.runs_on} | {r.you_engineer_features} | {r.intervals} | {r.explainability} | "
                  f"{r.minutes_A:.1f} / {r.minutes_B:.1f} | ${r.cost_A:.2f} / ${r.cost_B:.2f} |")
    return page, "\n".join(md) + "\n"


def main() -> None:
    page, md = build()
    (RESULTS_DIR / "report.html").write_text(page)
    (ROOT / "docs" / "results.md").write_text(md)
    print("wrote results/report.html and docs/results.md")


if __name__ == "__main__":
    main()
