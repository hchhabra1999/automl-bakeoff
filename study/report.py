"""Scaling-study report: accuracy, time, memory and cost against data size, per task.

    uv run python -m study.report         (after study.aggregate)
Writes results/scaling_report.html and docs/scaling_results.md.
"""
import html
import math

import pandas as pd

from bakeoff.config import RESULTS_DIR, ROOT
from bakeoff.report import CSS, _stack_labels

from .config import SIZES

NAMES = {  # key -> (label, colour var, dashed)
    "traditional": ("Traditional ML (scikit-learn)", "var(--s4)", False), "traditional_ml": ("Traditional ML (scikit-learn)", "var(--s4)", False),
    "autogluon": ("AutoGluon (medium)", "var(--s3)", False), "autogluon_best": ("AutoGluon (best_quality)", "var(--s3)", True),
    "bqml": ("BigQuery ML", "var(--s2)", False), "vertex_automl": ("Vertex AI AutoML", "var(--s1)", False),
    "baseline": ("Baseline: mean / base rate", "var(--base)", False), "linear": ("Baseline: linear / logistic", "var(--base)", True),
    "mean_28": ("Baseline: 28-day mean", "var(--base)", False), "snaive_7": ("Baseline: seasonal naive", "var(--base)", True),
}
EXTRA_CSS = ".chartgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:8px 24px}svg path.band{opacity:.16}"


def line_panel(series: dict, xlabel: str, ylabel: str, ylog: bool = False, fmt: str = "{:.3g}") -> str:
    """series: key -> sorted list of (x, y, lo, hi). Log x axis; optional log y. Direct labels at the right end."""
    w, h, l, b, t, r = 420, 280, 52, 38, 14, 128
    pts = [p for s in series.values() for p in s if p[1] is not None and not math.isnan(p[1])]
    if not pts:
        return ""
    xs = [p[0] for p in pts]
    x0, x1 = math.log10(min(xs)), math.log10(max(xs))
    x1 = x1 if x1 > x0 else x0 + 1
    ys = [p[1] for p in pts] + [p[3] for p in pts if p[3] is not None and not math.isnan(p[3])] + [p[2] for p in pts if p[2] is not None and not math.isnan(p[2])]
    f = (lambda v: math.log10(max(v, 1e-9))) if ylog else (lambda v: v)
    y0, y1 = min(map(f, ys)), max(map(f, ys))
    pad = (y1 - y0) * 0.08 or 1
    y0, y1 = y0 - pad, y1 + pad
    sx = lambda x: l + (w - l - r) * (math.log10(x) - x0) / (x1 - x0)
    sy = lambda v: t + (h - t - b) * (1 - (f(v) - y0) / (y1 - y0))
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(ylabel)} versus {html.escape(xlabel)}">']
    for x in sorted(set(xs)):
        lab = f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:g}k" if x >= 1e3 else f"{x:g}"
        out.append(f'<line x1="{sx(x):.1f}" x2="{sx(x):.1f}" y1="{t}" y2="{h - b}" stroke="var(--grid)"/><text class="m" x="{sx(x):.1f}" y="{h - b + 15}" text-anchor="middle">{lab}</text>')
    for k in range(5):
        v = y0 + (y1 - y0) * k / 4
        val = 10 ** v if ylog else v
        out.append(f'<text class="m" x="{l - 6}" y="{sy(10 ** v if ylog else v) + 4:.1f}" text-anchor="end">{fmt.format(val)}</text>')
    ends = []
    for key, s in series.items():
        s = [p for p in s if p[1] is not None and not math.isnan(p[1])]
        if not s:
            continue
        label, col, dash = NAMES.get(key, (key, "var(--ink2)", False))
        if len(s) > 1 and all(p[2] is not None and not math.isnan(p[2]) for p in s):
            up = " ".join(f"{sx(p[0]):.1f},{sy(p[3]):.1f}" for p in s)
            dn = " ".join(f"{sx(p[0]):.1f},{sy(p[2]):.1f}" for p in reversed(s))
            out.append(f'<path class="band" d="M{up} L{dn} Z" fill="{col}"/>')
        line = " ".join(f"{sx(p[0]):.1f},{sy(p[1]):.1f}" for p in s)
        out.append(f'<polyline points="{line}" fill="none" stroke="{col}" stroke-width="2"{" stroke-dasharray=\"5 3\"" if dash else ""}><title>{html.escape(label)}</title></polyline>')
        for p in s:
            out.append(f'<circle cx="{sx(p[0]):.1f}" cy="{sy(p[1]):.1f}" r="3.5" fill="{col}" stroke="var(--surface)" stroke-width="1.5"><title>{html.escape(label)}: {fmt.format(p[1])} at {p[0]:,}</title></circle>')
        ends.append({"label": label, "x0": sx(s[-1][0]) + 8, "x1": w, "y": sy(s[-1][1])})
    _stack_labels(ends, 12)
    for e in ends:
        out.append(f'<text x="{e["x0"]:.1f}" y="{e["ly"] + 4:.1f}" font-size="11">{html.escape(e["label"])}</text>')
    out.append(f'<text class="m" x="{l}" y="{h - 4}">{html.escape(xlabel)}</text><text class="m" x="2" y="11">{html.escape(ylabel)}</text></svg>')
    return "".join(out)


def _series(df: pd.DataFrame, xcol: str, ycol: str, lo: str | None = None, hi: str | None = None) -> dict:
    out = {}
    for c, g in df.groupby("contender"):
        g = g.sort_values(xcol)
        out[c] = [(float(r[xcol]), float(r[ycol]) if pd.notna(r[ycol]) else None,
                   float(r[lo]) if lo and pd.notna(r[lo]) else None, float(r[hi]) if hi and pd.notna(r[hi]) else None) for _, r in g.iterrows()]
    return out


def build() -> tuple[str, str]:
    tab = pd.read_csv(RESULTS_DIR / "study" / "scaling_tabular.csv")
    fc = pd.read_csv(RESULTS_DIR / "study" / "scaling_forecast.csv")
    reg, clf = tab[tab["task"] == "reg"], tab[tab["task"] == "clf"]
    panels = [
        ("Regression: trip-duration error (MAE, minutes; lower is better)", line_panel(_series(reg, "n_train", "mae", "mae_lo", "mae_hi"), "training rows", "MAE (min)", fmt="{:.2f}")),
        ("Classification: low-tip detection (PR-AUC; higher is better)", line_panel(_series(clf, "n_train", "pr_auc", "pr_auc_lo", "pr_auc_hi"), "training rows", "PR-AUC", fmt="{:.3f}")),
        ("Forecasting: daily pickups per zone (WAPE; lower is better)", line_panel(_series(fc, "n_series", "wape", "wape_lo", "wape_hi"), "number of series (3 years each)", "WAPE", fmt="{:.3f}")),
        ("Fit + predict time, regression (seconds, log scale)", line_panel(_series(reg, "n_train", "seconds"), "training rows", "seconds", ylog=True)),
        ("Peak memory, regression (GB, as measured per cell)", line_panel(_series(reg.dropna(subset=["peak_rss_gb"]), "n_train", "peak_rss_gb"), "training rows", "GB", fmt="{:.1f}")),
        ("Cost, regression (USD per cell, log scale)", line_panel(_series(reg[reg["cost_usd"] > 0], "n_train", "cost_usd"), "training rows", "USD", ylog=True, fmt="{:.2f}")),
    ]
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>Scaling study</title><style>{CSS}{EXTRA_CSS}</style></head><body><h1>Scaling study: what changes as data grows</h1>"
            '<p class="sub">Real NYC taxi data. Shaded bands are 95% bootstrap intervals; where bands overlap, the difference is within noise. '
            "A contender missing at a size was not run (usually because of cost); see the notes.</p><div class=\"chartgrid\">"
            + "".join(f'<figure class="panel"><figcaption><b>{html.escape(t)}</b></figcaption>{svg}</figure>' for t, svg in panels)
            + "</div></body></html>")
    md = ["# Scaling study results (generated by `study.report`)", "", "## Regression: trip duration, MAE in minutes (lower is better)", ""]
    for name, d, col in (("reg", reg, "mae"), ("clf", clf, "pr_auc")):
        if name == "clf":
            md += ["", "## Classification: low tip, PR-AUC (higher is better)", ""]
        pv = d.pivot(index="contender", columns="size", values=col)[[s for s in SIZES if s in set(d["size"])]]
        md += ["| Contender | " + " | ".join(pv.columns) + " |", "|---" * (len(pv.columns) + 1) + "|"]
        md += [f"| {NAMES.get(c, (c,))[0]} | " + " | ".join("n/a" if pd.isna(v) else f"{v:.3f}" for v in pv.loc[c]) + " |" for c in pv.index]
    md += ["", "## Forecasting: WAPE by number of series (lower is better)", ""]
    pv = fc.pivot(index="contender", columns="n_series", values="wape")
    md += ["| Contender | " + " | ".join(str(c) for c in pv.columns) + " |", "|---" * (len(pv.columns) + 1) + "|"]
    md += [f"| {NAMES.get(c, (c,))[0]} | " + " | ".join("n/a" if pd.isna(v) else f"{v:.3f}" for v in pv.loc[c]) + " |" for c in pv.index]
    return page, "\n".join(md) + "\n"


def main() -> None:
    page, md = build()
    del page  # the old chart page is superseded by the insight-led report in report_page.py
    from .report_page import write as write_page
    write_page()
    (ROOT / "docs" / "scaling_results.md").write_text(md)
    print("wrote results/scaling_report.html and docs/scaling_results.md")


if __name__ == "__main__":
    main()
