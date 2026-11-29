"""Build README.md from README.template.md and the study results, and publish the report assets under docs/.

    uv run python scripts/build_readme.py

Every table in the README is generated from results/study/*.csv, so no figure is typed by hand. The script also copies the
interactive report (results/scaling_report.html) to docs/scaling_report.html and the three result CSVs to docs/data/, because
results/ is git-ignored and a cloned repo needs something to link to.
"""
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
S = ROOT / "results" / "study" if (ROOT / "results" / "study" / "scaling_tabular.csv").exists() else ROOT / "docs" / "data"
SIZES = ["10k", "100k", "1m", "10m"]
SIZE_LABEL = {"10k": "10k", "100k": "100k", "1m": "1M", "10m": "10M"}
MAIN = ["autogluon", "traditional", "vertex_automl", "bqml"]
NAME = {"autogluon": "AutoGluon", "autogluon_best": "AutoGluon (best quality)", "traditional": "Hand-built ML", "vertex_automl": "Vertex AI AutoML",
        "bqml": "BigQuery ML", "baseline": "Baseline: mean / base rate", "linear": "Baseline: linear / logistic",
        "snaive_7": "Baseline: seasonal naive", "mean_28": "Baseline: 28-day mean"}


def load():
    return (pd.read_csv(S / "scaling_tabular.csv"), pd.read_csv(S / "scaling_forecast.csv"), pd.read_csv(S / "paired_tests.csv"))


def verdict_vs(pr: pd.DataFrame, task: str, size: str, a: str, b: str) -> str:
    d = pr[(pr["task"] == task) & (pr["size"].astype(str) == size) & (((pr["a"] == a) & (pr["b"] == b)) | ((pr["a"] == b) & (pr["b"] == a)))]
    if d.empty:
        return "n/a"
    return "yes" if "better" in str(d.iloc[0]["verdict"]) else "tie"


def bar(gap: float, scale: float) -> str:
    n = 0 if scale <= 0 else round(gap / scale * 14)
    return ("█" * n) if n else "·"


def fmt_time(x) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    x = float(x)
    return f"{x:.0f} s" if x < 120 else (f"{x / 60:.1f} min" if x < 600 else (f"{x / 60:.0f} min" if x < 7200 else f"{x / 3600:.1f} h"))


def fmt_cost(c: str, x) -> str:
    if c in ("autogluon", "autogluon_best"):
        return "VM only"
    if c == "traditional":
        return "$0"
    return "n/a" if x is None or pd.isna(x) else f"${float(x):.2f}"


def h2h(rows: list[dict], task: str, size: str, metric: str, higher: bool, d: int, with_time: bool, pr: pd.DataFrame) -> str:
    """Ranked head-to-head table: result with 95% interval, gap to best as a text bar, and the paired-test verdict vs the best."""
    rows = sorted(rows, key=lambda r: -r["v"] if higher else r["v"])
    best = rows[0]
    gaps = [((best["v"] - r["v"]) if higher else (r["v"] - best["v"])) / best["v"] * 100 for r in rows]
    scale = max(gaps) or 1
    head = f"| # | Contender | {metric} (95% interval) | Gap to best | Real gap vs best? |" + (" Time | Cost |" if with_time else "")
    sep = "|---|---|---|---|---|" + ("---|---|" if with_time else "")
    out = [head, sep]
    for i, (r, g) in enumerate(zip(rows, gaps), 1):
        real = "best" if r is best else verdict_vs(pr, task, size, best["key"], r["key"])
        line = (f"| {i} | {NAME[r['key']]} | {'**' if r is best else ''}{r['v']:.{d}f}{'**' if r is best else ''} ({r['lo']:.{d}f} to {r['hi']:.{d}f}) | `{bar(g, scale)}` {'+' + format(g, '.1f') + '%' if g else ''} | {real} |")
        if with_time:
            line += f" {fmt_time(r['seconds'])} | {fmt_cost(r['key'], r['cost'])} |"
        out.append(line)
    return "\n".join(out)


def tab_rows(tab: pd.DataFrame, task: str, size: str, col: str, keys: list[str]) -> list[dict]:
    d = tab[(tab["task"] == task) & (tab["size"] == size)].set_index("contender")
    return [{"key": k, "v": float(d.loc[k, col]), "lo": float(d.loc[k, f"{col}_lo"]), "hi": float(d.loc[k, f"{col}_hi"]),
             "seconds": float(d.loc[k, "seconds"]), "cost": d.loc[k, "cost_usd"]} for k in keys if k in d.index]


def grid(tab: pd.DataFrame, task: str, col: str, higher: bool, d: int) -> str:
    sub = tab[tab["task"] == task]
    keys = [*MAIN, "autogluon_best", "baseline", "linear"]
    best = {s: (sub[(sub["size"] == s) & sub["contender"].isin(MAIN)][col].max() if higher else sub[(sub["size"] == s) & sub["contender"].isin(MAIN)][col].min())
            for s in SIZES}
    out = ["| Contender | " + " | ".join(SIZE_LABEL[s] for s in SIZES) + " |", "|---|" + "---|" * len(SIZES)]
    for k in keys:
        cells = []
        for s in SIZES:
            r = sub[(sub["contender"] == k) & (sub["size"] == s)]
            if r.empty:
                cells.append("n/a")
            else:
                v = float(r.iloc[0][col])
                txt = f"{v:.{d}f}"
                cells.append(f"**{txt}**" if k in MAIN and abs(v - best[s]) < 1e-12 else txt)
        out.append(f"| {NAME[k]} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def fc_grid(fc: pd.DataFrame) -> str:
    keys = [*MAIN, "snaive_7", "mean_28"]
    sizes = [10, 30, 95]
    best = {n: fc[(fc["size"] == n) & fc["contender"].isin(MAIN)]["wape"].min() for n in sizes}
    out = ["| Contender | 10 series | 30 series | 95 series |", "|---|---|---|---|"]
    for k in keys:
        cells = []
        for n in sizes:
            r = fc[(fc["contender"] == k) & (fc["size"] == n)]
            if r.empty:
                cells.append("n/a")
            else:
                v = float(r.iloc[0]["wape"])
                cells.append(f"**{v:.3f}**" if k in MAIN and abs(v - best[n]) < 1e-12 else f"{v:.3f}")
        out.append(f"| {NAME[k]} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def gap_table(pr: pd.DataFrame) -> str:
    out = ["| Training rows | Regression: AutoGluon's lead | Real? | Classification: AutoGluon's lead | Real? |", "|---|---|---|---|---|"]
    for s in SIZES:
        cells = []
        for task in ("reg", "clf"):
            r = pr[(pr["task"] == task) & (pr["size"].astype(str) == s) & (pr["a"] == "autogluon") & (pr["b"] == "traditional")].iloc[0]
            g = float(r["gain_a_over_b"]) * 100
            cells += [f"{g:.1f}%", "**yes**" if str(r["verdict"]).startswith("autogluon") else "tie"]
        out.append(f"| {SIZE_LABEL[s]} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    return "\n".join(out)


def cost_table(tab: pd.DataFrame) -> str:
    g = tab.set_index(["task", "contender", "size"])

    def cell(task, c, s, col):
        try:
            v = g.loc[(task, c, s), col]
        except KeyError:
            return None
        return None if pd.isna(v) else float(v)

    def pair(f, a, b):
        return f"{f(a)} / {f(b)}"
    out = ["| Contender | 1M rows: time | 1M rows: cost | 10M rows: time | 10M rows: peak memory | 10M rows: cost |", "|---|---|---|---|---|---|"]
    for c in MAIN:
        t = lambda x: "not run" if x is None else fmt_time(x)
        m10 = [cell("reg", c, "10m", "peak_rss_gb"), cell("clf", c, "10m", "peak_rss_gb")]
        mem = "not run" if cell("reg", c, "10m", "seconds") is None else ("managed" if not any(m10) else f"{m10[0]:.1f} / {m10[1]:.1f} GB")
        cc = lambda x, c=c: fmt_cost(c, x) if x is not None else "not run"
        out.append(f"| {NAME[c]} | {pair(t, cell('reg', c, '1m', 'seconds'), cell('clf', c, '1m', 'seconds'))} | "
                   f"{pair(cc, cell('reg', c, '1m', 'cost_usd'), cell('clf', c, '1m', 'cost_usd'))} | "
                   f"{pair(t, cell('reg', c, '10m', 'seconds'), cell('clf', c, '10m', 'seconds'))} | {mem} | "
                   f"{pair(cc, cell('reg', c, '10m', 'cost_usd'), cell('clf', c, '10m', 'cost_usd'))} |")
    return "\n".join(out)


def coverage(tab: pd.DataFrame, fc: pd.DataFrame) -> str:
    out = ["| Contender | Regression (training rows) | Classification (training rows) | Forecasting (series) |", "|---|---|---|---|"]
    for c in MAIN:
        parts = []
        for task in ("reg", "clf"):
            sizes = [SIZE_LABEL[s] for s in SIZES if not tab[(tab["task"] == task) & (tab["contender"] == c) & (tab["size"] == s)].empty]
            parts.append(", ".join(sizes) or "n/a")
        ser = ", ".join(str(n) for n in (10, 30, 95) if not fc[(fc["contender"] == c) & (fc["size"] == n)].empty)
        out.append(f"| {NAME[c]} | {parts[0]} | {parts[1]} | {ser or 'n/a'} |")
    return "\n".join(out)


def heatmap(tab: pd.DataFrame, fc: pd.DataFrame, pr: pd.DataFrame) -> str:
    """Who wins where: one cell per contender and scenario, coloured by the gap to the best and the paired-test verdict."""
    cols = ([("reg", s, f"R {SIZE_LABEL[s]}") for s in SIZES] + [("clf", s, f"C {SIZE_LABEL[s]}") for s in SIZES]
            + [("fc", str(n), f"F {n}") for n in (10, 30, 95)])
    higher = {"reg": False, "clf": True, "fc": False}

    def value(task, size, k):
        if task == "fc":
            r = fc[(fc["contender"] == k) & (fc["size"] == int(size))]
            return None if r.empty else float(r.iloc[0]["wape"])
        r = tab[(tab["task"] == task) & (tab["contender"] == k) & (tab["size"] == size)]
        return None if r.empty else float(r.iloc[0]["mae" if task == "reg" else "pr_auc"])
    grid_ = {}
    for task, size, _ in cols:
        vals = {k: value(task, size, k) for k in MAIN}
        present = {k: v for k, v in vals.items() if v is not None}
        best_k = (max if higher[task] else min)(present, key=present.get)
        cells = {}
        for k in MAIN:
            v = vals[k]
            if v is None:
                cells[k] = "⬜"
            elif k == best_k:
                cells[k] = "🥇"
            else:
                gap = abs(v - present[best_k]) / present[best_k] * 100
                tie = verdict_vs(pr, task, size, best_k, k) == "tie"
                num = f"{gap:.1f}%" if gap < 10 else f"{gap:.0f}%"
                cells[k] = f"🟩 {num}" if tie else (f"🟨 {num}" if gap < 10 else f"🟥 {num}")
        grid_[(task, size)] = cells
    out = ["| Contender | " + " | ".join(c[2] for c in cols) + " |", "|---|" + ":-:|" * len(cols)]
    for k in MAIN:
        out.append(f"| {NAME[k]} | " + " | ".join(grid_[(t, s)][k] for t, s, _ in cols) + " |")
    out.append("")
    out.append("`R` regression (training rows) · `C` classification (training rows) · `F` forecasting (series).  ")
    out.append("🥇 best · 🟩 statistically tied with the best (under the 2% rule) · 🟨 real gap under 10% · 🟥 real gap of 10% or more · ⬜ not run.  ")
    out.append("The number is the gap to the best result, as a percentage of that result.")
    return "\n".join(out)


def kpi(tab: pd.DataFrame, fc: pd.DataFrame, pr: pd.DataFrame) -> str:
    cells = int(tab["contender"].isin(MAIN).sum() + fc["contender"].isin(MAIN).sum())
    items = [("4", "contenders"), ("3", "tasks"), ("10 → 10M", "training rows"), (str(cells), "contender-cells scored"),
             (str(len(pr)), "paired tests"), ("5", "pre-registered hypotheses")]
    return ("| " + " | ".join(f"**{v}**" for v, _ in items) + " |\n|" + ":-:|" * len(items) + "\n| " + " | ".join(lbl for _, lbl in items) + " |")


def main() -> None:
    tab, fc, pr = load()
    reg = h2h(tab_rows(tab, "reg", "1m", "mae", [*MAIN, "autogluon_best"]), "reg", "1m", "MAE (min)", False, 3, True, pr)
    clf = h2h(tab_rows(tab, "clf", "1m", "pr_auc", [*MAIN, "autogluon_best"]), "clf", "1m", "PR-AUC", True, 4, True, pr)
    f95 = fc[fc["size"] == 95].set_index("contender")
    fcr = [{"key": k, "v": float(f95.loc[k, "wape"]), "lo": float(f95.loc[k, "wape_lo"]), "hi": float(f95.loc[k, "wape_hi"]), "seconds": None, "cost": None}
           for k in [*MAIN, "snaive_7", "mean_28"]]
    fcq = h2h(fcr, "fc", "95", "WAPE", False, 4, False, pr)
    fills = {"{{H2H_REG}}": reg, "{{H2H_CLF}}": clf, "{{H2H_FC}}": fcq,
             "{{GRID_REG}}": grid(tab, "reg", "mae", False, 3), "{{GRID_CLF}}": grid(tab, "clf", "pr_auc", True, 3), "{{GRID_FC}}": fc_grid(fc),
             "{{GAP}}": gap_table(pr), "{{COST}}": cost_table(tab), "{{COVERAGE}}": coverage(tab, fc),
             "{{HEATMAP}}": heatmap(tab, fc, pr), "{{KPI}}": kpi(tab, fc, pr)}
    text = (ROOT / "README.template.md").read_text()
    for k, v in fills.items():
        assert k in text, f"placeholder {k} missing from README.template.md"
        text = text.replace(k, v)
    assert "{{" not in text, "unfilled placeholder left in README"
    (ROOT / "README.md").write_text(text)
    # charts (SVG, light and dark) and report assets; results/ is git-ignored, docs/ is what gets published
    from charts import write_all
    written = write_all(ROOT / "docs" / "img", tab, fc, pr)
    if S != ROOT / "docs" / "data":
        (ROOT / "docs" / "data").mkdir(exist_ok=True)
        for f in ("scaling_tabular.csv", "scaling_forecast.csv", "paired_tests.csv"):
            shutil.copy(S / f, ROOT / "docs" / "data" / f)
    report = ROOT / "results" / "scaling_report.html"
    if report.exists():
        shutil.copy(report, ROOT / "docs" / "scaling_report.html")
    print(f"README.md built; {len(written)} charts written to docs/img; report assets refreshed when results/ is present")


if __name__ == "__main__":
    main()
