"""Draw checkpoint evaluation curves (eval_curve.csv) as one or more side-by-side panels.

    python plot_eval_curves.py --output outputs/curves.png \
        --panel "B. 8x6 learning curve" "17x4=outputs/ntuple_afterstate_dqn_5m" "8x6=outputs/ntuple_8x6_afterstate_dqn_5m" \
        --panel "C. 12x6 learning curve" "17x4=outputs/ntuple_afterstate_dqn_5m" "12x6=outputs/ntuple_12x6_afterstate_dqn_5m"

Each --panel takes a title, then LABEL=RUN_FOLDER for every line (in the order of the legend).
Lines go from light to dark blue in that order; the last line of a panel is orange, the first is a grey
dashed line when --first-is-baseline is given. Each line ends with "label score" at its last point.
Panels share the y axis. --band adds a ±1 standard-error band (100 games: roughly ±300-500 points).
"""
import argparse
from pathlib import Path
import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for font in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
        if font in names:   # Korean labels need a Korean font
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def load_curve(run):
    from eval_curve import read_curve
    rows = [r for r in read_curve(Path(run) / "eval_curve.csv") if r["mean_score"] not in ("", None)]
    if not rows:
        raise SystemExit(f"No evaluation points in {Path(run) / 'eval_curve.csv'}: run eval_curve.py "
                         f"or train_eval_curve.py first")
    rows.sort(key=lambda r: int(r["env_steps"]))
    steps = np.array([int(r["env_steps"]) for r in rows])
    means = np.array([float(r["mean_score"]) for r in rows])
    se = np.array([float(r["score_se"]) if r["score_se"] else 0.0 for r in rows])
    return steps, means, se


def colours(n, first_is_baseline):
    plt = _plt()
    blues = plt.get_cmap("Blues")
    out, start = [], 0
    if first_is_baseline and n > 1:
        out.append(("#8c8c8c", "--")); start = 1
    middle = max(n - start - 1, 0)
    for i in range(middle):
        out.append((blues(0.45 + 0.5 * i / max(middle - 1, 1)), "-"))
    if n - start >= 1:
        out.append(("#f07a2a", "-"))
    return out[:n]


def plot_panels(panels, output, title=None, band=False, first_is_baseline=False):
    """panels = [(panel title, [(label, run folder), ...]), ...]"""
    plt = _plt()
    data = [[(label, *load_curve(run)) for label, run in runs] for _, runs in panels]
    top = max(m.max() for panel in data for _, _, m, _ in panel)
    xmax = max(s.max() for panel in data for _, s, _, _ in panel)
    mill = xmax >= 1_000_000
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.8), sharey=True, squeeze=False)
    for ax, (ptitle, _), lines in zip(axes[0], panels, data):
        styles = colours(len(lines), first_is_baseline)
        ends = []
        for (label, steps, means, se), (colour, dash) in zip(lines, styles):
            x = steps / (1e6 if mill else 1e3)
            ax.plot(x, means, dash, color=colour, marker="o", markersize=3.5, linewidth=2, label=label)
            if band:
                ax.fill_between(x, means - se, means + se, color=colour, alpha=0.15, linewidth=0)
            ends.append([means[-1], x[-1], label, colour])
        gap = 0.04 * top * 1.12   # keep end labels at least ~4% of the axis apart
        ends.sort(key=lambda e: e[0])
        placed = []
        for value, xend, label, colour in ends:
            y = max(value, placed[-1] + gap) if placed else value
            placed.append(y)
            dx = 0.02 * xmax / (1e6 if mill else 1e3)
            ax.annotate(f"{label} {value:,.0f}", xy=(xend, value), xytext=(xend + dx, y), textcoords="data",
                        va="center", fontsize=9, color="#333333", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.8) if y != value else None)
        ax.set_title(ptitle, loc="left", fontsize=12)
        ax.set_xlim(0, xmax / (1e6 if mill else 1e3) * 1.02)
        ax.set_xlabel("학습 env step")
        ax.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}{'M' if mill else 'k'}"))
    axes[0][0].set_ylim(0, top * 1.12)
    axes[0][0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[0][0].set_ylabel("평균 점수 (evaluate.py)")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color="#555555")
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description="Plot eval_curve.csv files as side-by-side panels")
    parser.add_argument("--panel", nargs="+", action="append", required=True, metavar="TITLE LABEL=RUN",
                        help="a panel title, then LABEL=RUN_FOLDER for each line")
    parser.add_argument("--output", default="outputs/eval_curves.png")
    parser.add_argument("--title")
    parser.add_argument("--band", action="store_true", help="shade ±1 standard error")
    parser.add_argument("--first-is-baseline", action="store_true", help="draw each panel's first line grey dashed")
    args = parser.parse_args()
    panels = []
    for spec in args.panel:
        if len(spec) < 2:
            parser.error("--panel needs a title and at least one LABEL=RUN")
        runs = []
        for item in spec[1:]:
            if "=" not in item:
                parser.error(f"{item!r}: expected LABEL=RUN_FOLDER")
            label, run = item.split("=", 1)
            runs.append((label, run))
        panels.append((spec[0], runs))
    print(plot_panels(panels, args.output, args.title, args.band, args.first_is_baseline))


if __name__ == "__main__":
    main()
