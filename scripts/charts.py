"""Static SVG charts for the README, in light and dark variants (GitHub picks one with <picture>).

Imported by build_readme.py. Colours are the validated categorical palette (slots 1 to 4, fixed per contender); text uses ink
tokens, never the series colour; lines are 2px, markers have a 2px surface ring, grids are solid hairlines. Every mark carries a
<title>, so hovering shows its value when the SVG is opened directly.
"""
import math
from xml.sax.saxutils import escape

import pandas as pd

SIZES = ["10k", "100k", "1m", "10m"]
SIZE_LABEL = {"10k": "10k", "100k": "100k", "1m": "1M", "10m": "10M"}
MAIN = ["autogluon", "traditional", "vertex_automl", "bqml"]
NAME = {"autogluon": "AutoGluon", "traditional": "Hand-built ML", "vertex_automl": "Vertex AI AutoML", "bqml": "BigQuery ML"}

THEMES = {
    "light": {"ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2", "surface": "#ffffff", "good": "#006c10",
              "series": ["#257de0", "#f47230", "#00b894", "#f2a600"]},
    "dark": {"ink": "#efefef", "ink2": "#9c9c9c", "grid": "#30363d", "axis": "#484f58", "surface": "#0d1117", "good": "#53c556",
             "series": ["#338ced", "#e76624", "#00a888", "#d28e05"]},
}
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = (hi - lo) or 1.0
    step0 = span / (n - 1)
    mag = 10 ** math.floor(math.log10(step0))
    norm = step0 / mag
    step = (1 if norm < 1.5 else 2 if norm < 3 else 5 if norm < 7 else 10) * mag
    a, b = math.floor(lo / step + 1e-9) * step, math.ceil(hi / step - 1e-9) * step
    out, v = [], a
    while v <= b + step / 2:
        out.append(round(v, 10))
        v += step
    return out


def _text(x, y, s, size=12, fill="#666", anchor="start", weight="normal") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(str(s))}</text>')


def _legend(t: dict, x: float, y: float) -> str:
    parts, cx = [], x
    for i, k in enumerate(MAIN):
        parts.append(f'<line x1="{cx:.1f}" y1="{y - 4:.1f}" x2="{cx + 18:.1f}" y2="{y - 4:.1f}" stroke="{t["series"][i]}" stroke-width="2" stroke-linecap="round"/>')
        parts.append(_text(cx + 24, y, NAME[k], 12, t["ink2"]))
        cx += 24 + len(NAME[k]) * 6.7 + 18
    return "".join(parts)


def line_chart(theme: str, title: str, subtitle: str, xlabels: list[str], curves: dict, d: int, alt: str) -> str:
    """curves: contender -> list of {v, lo, hi} or None, aligned with xlabels."""
    t = THEMES[theme]
    W, H, ml, mr, mt, mb = 560, 330, 54, 16, 84, 36
    pw, ph, n = W - ml - mr, H - mt - mb, len(xlabels)
    vals = [p["v"] for k in MAIN for p in curves[k] if p]
    span = (max(vals) - min(vals)) or 1.0
    ticks = nice_ticks(min(vals) - span * 0.1, max(vals) + span * 0.1)
    y0, y1 = ticks[0], ticks[-1]

    def X(i):
        return ml + (i + 0.5) * pw / n

    def Y(v):
        return mt + ph - (v - y0) / (y1 - y0) * ph
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{escape(alt)}">',
         f"<title>{escape(alt)}</title>", _text(16, 22, title, 15, t["ink"], weight="600"), _text(16, 40, subtitle, 12, t["ink2"]),
         _legend(t, 16, 64)]
    for tk in ticks:
        s.append(f'<line x1="{ml}" y1="{Y(tk):.1f}" x2="{W - mr}" y2="{Y(tk):.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
        s.append(_text(ml - 8, Y(tk) + 4, f"{tk:.{d}f}", 11, t["ink2"], "end"))
    s.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{W - mr}" y2="{mt + ph}" stroke="{t["axis"]}" stroke-width="1"/>')
    for i, lab in enumerate(xlabels):
        s.append(_text(X(i), H - 12, lab, 12, t["ink2"], "middle"))
    for ci, k in enumerate(MAIN):
        pts = [(X(i), Y(p["v"])) if p else None for i, p in enumerate(curves[k])]
        seg = []
        for p in [*pts, None]:
            if p is not None:
                seg.append(p)
                continue
            if len(seg) > 1:
                path = "M" + "L".join(f"{a:.1f},{b:.1f}" for a, b in seg)
                s.append(f'<path d="{path}" fill="none" stroke="{t["series"][ci]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
            seg = []
    for ci, k in enumerate(MAIN):
        for i, p in enumerate(curves[k]):
            if p:
                tip = f'{NAME[k]}, {xlabels[i]}: {p["v"]:.{d + 1}f} (95% interval {p["lo"]:.{d + 1}f} to {p["hi"]:.{d + 1}f})'
                s.append(f'<circle cx="{X(i):.1f}" cy="{Y(p["v"]):.1f}" r="4.5" fill="{t["series"][ci]}" stroke="{t["surface"]}" stroke-width="2"><title>{escape(tip)}</title></circle>')
    s.append("</svg>")
    return "\n".join(s)


def _bar(x: float, y_top: float, base: float, w: float, r: float = 4) -> str:
    """Column with a rounded top and a square base."""
    h = base - y_top
    r = min(r, h / 2) if h > 0 else 0
    return (f"M{x:.1f},{base:.1f}V{y_top + r:.1f}Q{x:.1f},{y_top:.1f} {x + r:.1f},{y_top:.1f}H{x + w - r:.1f}"
            f"Q{x + w:.1f},{y_top:.1f} {x + w:.1f},{y_top + r:.1f}V{base:.1f}Z")


def gap_chart(theme: str, gaps: dict) -> str:
    """gaps: {'reg': [{size, gain, real}...], 'clf': [...]}. Two panels of columns with the 2% threshold."""
    t = THEMES[theme]
    W, H = 560, 310
    svg_open = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
                f'aria-label="AutoGluon lead over the hand-built model by training size, regression and classification">')
    s = [svg_open,
         "<title>AutoGluon's lead over the hand-built model shrinks as data grows</title>",
         _text(16, 22, "AutoGluon's lead over the hand-built model", 15, t["ink"], weight="600"),
         _text(16, 40, "% better, by training rows. A lead of 2% or more with an interval excluding zero is real.", 12, t["ink2"])]
    for pi, (task, label) in enumerate((("reg", "Regression (MAE)"), ("clf", "Classification (PR-AUC)"))):
        x0, pw = (46 if pi == 0 else 312), 220
        top, base = 86, 236
        data = gaps[task]
        ticks = nice_ticks(0, max(max(g["gain"] for g in data), 2.5), 4)
        ymax = ticks[-1]

        def Y(v, base=base, top=top, ymax=ymax):
            return base - v / ymax * (base - top)
        s.append(_text(x0 - 30, 66, label, 13, t["ink"], weight="600"))
        for tk in ticks:
            s.append(f'<line x1="{x0}" y1="{Y(tk):.1f}" x2="{x0 + pw}" y2="{Y(tk):.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
            s.append(_text(x0 - 6, Y(tk) + 4, f"{tk:g}%", 11, t["ink2"], "end"))
        slot = pw / len(data)
        for i, g in enumerate(data):
            cx = x0 + (i + 0.5) * slot
            yt = Y(max(g["gain"], 0))
            tip = f'{g["size"]} rows: AutoGluon ahead by {g["gain"]:.1f}% ({"real gain" if g["real"] else "tie under the 2% rule"})'
            s.append(f'<path d="{_bar(cx - 12, yt, base, 24)}" fill="{t["series"][0]}"><title>{escape(tip)}</title></path>')
            s.append(_text(cx, yt - 6, f'{g["gain"]:.1f}%', 12, t["ink"], "middle", "600"))
            s.append(_text(cx, base + 18, g["size"], 12, t["ink"], "middle"))
            s.append(_text(cx, base + 34, "real" if g["real"] else "tie", 12, t["good"] if g["real"] else t["ink2"], "middle", "600" if g["real"] else "normal"))
        s.append(f'<line x1="{x0}" y1="{Y(2):.1f}" x2="{x0 + pw}" y2="{Y(2):.1f}" stroke="{t["ink2"]}" stroke-width="1"/>')
        s.append(_text(x0 + pw, Y(2) - 5, "2% threshold", 11, t["ink2"], "end"))
        s.append(f'<line x1="{x0}" y1="{base}" x2="{x0 + pw}" y2="{base}" stroke="{t["axis"]}" stroke-width="1"/>')
    s.append("</svg>")
    return "\n".join(s)


def curves_from(tab: pd.DataFrame, task: str, col: str) -> dict:
    out = {}
    for k in MAIN:
        by = tab[(tab["task"] == task) & (tab["contender"] == k)].set_index("size")
        out[k] = [None if s not in by.index else {"v": float(by.loc[s, col]), "lo": float(by.loc[s, f"{col}_lo"]), "hi": float(by.loc[s, f"{col}_hi"])}
                  for s in SIZES]
    return out


def fc_curves(fc: pd.DataFrame) -> dict:
    out = {}
    for k in MAIN:
        by = fc[fc["contender"] == k].set_index("size")
        out[k] = [None if n not in by.index else {"v": float(by.loc[n, "wape"]), "lo": float(by.loc[n, "wape_lo"]), "hi": float(by.loc[n, "wape_hi"])}
                  for n in (10, 30, 95)]
    return out


def gaps_from(pr: pd.DataFrame) -> dict:
    out = {}
    for task in ("reg", "clf"):
        rows = []
        for s in SIZES:
            r = pr[(pr["task"] == task) & (pr["size"].astype(str) == s) & (pr["a"] == "autogluon") & (pr["b"] == "traditional")].iloc[0]
            rows.append({"size": SIZE_LABEL[s], "gain": float(r["gain_a_over_b"]) * 100, "real": str(r["verdict"]).startswith("autogluon")})
        out[task] = rows
    return out


def write_all(out_dir, tab: pd.DataFrame, fc: pd.DataFrame, pr: pd.DataFrame) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "scaling_reg": lambda th: line_chart(th, "Regression: trip-duration error", "MAE in minutes, lower is better", [SIZE_LABEL[s] for s in SIZES],
                                             curves_from(tab, "reg", "mae"), 2, "Regression MAE by training rows for four contenders"),
        "scaling_clf": lambda th: line_chart(th, "Classification: low-tip detection", "PR-AUC, higher is better", [SIZE_LABEL[s] for s in SIZES],
                                             curves_from(tab, "clf", "pr_auc"), 3, "Classification PR-AUC by training rows for four contenders"),
        "scaling_fc": lambda th: line_chart(th, "Forecasting: daily pickups per zone", "WAPE, lower is better", ["10 series", "30 series", "95 series"],
                                            fc_curves(fc), 3, "Forecasting WAPE by number of series for four contenders"),
        "gap": lambda th: gap_chart(th, gaps_from(pr)),
    }
    written = []
    for name, fn in specs.items():
        for th in ("light", "dark"):
            (out_dir / f"{name}_{th}.svg").write_text(fn(th))
            written.append(f"{name}_{th}.svg")
    return written
