"""Plot the propagator curves written by propagators.py.

Two figures, as in the original notebook:

* a grid with one panel per time window, epitope and non-epitope curves
  together;
* an overlay of the windows in one panel, epitope solid and non-epitope dashed.

Bootstrap confidence bands are drawn when --ci is given and skipped otherwise.
The CI file is long format with columns prefix, row, lower, upper, where prefix
is '<curve>_<start>-<finish>' and row indexes the threshold grid.

    python plot_propagators.py prop_out --output_dir figures --control \\
        --ci all_ci.csv --label "countries semesters"
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EP_COLOR = "#344e41"
NONEP_COLOR = "#fb6f92"
OVERLAY_COLORS = ["#ffa5ab", "#000000", "#9c6644"]

# window index -> name used in the overlay legend
WINDOW_NAMES = {0: "precovid", 1: "covid", 2: "postcovid"}

FILENAME = re.compile(r"^(?P<curve>.+)_(?P<start>-?[\d.]+)-(?P<finish>-?[\d.]+)\.csv$")


def load_curves(input_dir):
    """Read the propagator CSVs into {(start, finish): {curve: table}}."""
    windows = {}
    for path in sorted(Path(input_dir).glob("*.csv")):
        match = FILENAME.match(path.name)
        if not match:
            continue
        window = (float(match["start"]), float(match["finish"]))
        windows.setdefault(window, {})[match["curve"]] = pd.read_csv(path)
    return order_windows(windows)


def parse_window(text):
    """Parse a 'start:finish' window given on the command line."""
    start, _, finish = text.partition(":")
    if not finish:
        raise argparse.ArgumentTypeError(f"window must look like 'start:finish', got {text!r}")
    return float(start), float(finish)


def ci_key(prefix):
    """(curve, start, finish) out of a file stem or a CI prefix.

    propagators.py spells a window the way str() does, so (0, 2026) becomes
    '0-2026' while (2018.0, 2020.5) becomes '2018.0-2020.5'. Comparing the
    numbers instead of the text makes the two spellings match.
    """
    match = FILENAME.match(f"{prefix}.csv")
    if not match:
        return None
    return match["curve"], float(match["start"]), float(match["finish"])


def is_baseline(window, windows):
    """True when this window contains every other one, i.e. the whole series.

    Such a window is a baseline rather than a period: it goes last in the grid
    and is left out of the overlay.
    """
    others = [other for other in windows if other != window]
    return bool(others) and all(window[0] <= other[0] and window[1] >= other[1]
                                for other in others)


def order_windows(windows):
    """Chronological, with the baseline window last."""
    items = sorted(windows.items())
    return dict([i for i in items if not is_baseline(i[0], windows)]
                + [i for i in items if is_baseline(i[0], windows)])


def curve_names(control):
    """Which pair of curves to draw: against the region's own synonymous, or against all."""
    return ("ep_control", "nonep_control") if control else ("ep", "nonep")


# how many synonymous mutations must have crossed a threshold for the ratio
# there to mean anything; the control curves share one denominator, so the
# count is over the whole protein and the floor is higher
MIN_SYN = {False: 2, True: 10}

# where each curve's synonymous denominator is counted
SYN_CROSSED = {"ep": "crossed_syn_ep", "nonep": "crossed_syn_nonep",
               "ep_control": "crossed_syn_all", "nonep_control": "crossed_syn_all"}


def usable_points(table, curve, min_syn):
    """Mask of the thresholds whose synonymous denominator is big enough.

    Below the floor the ratio rests on one or two mutations and swings between
    zero and very large values, which reads as signal rather than as noise.
    """
    if not min_syn:
        return pd.Series(True, index=table.index)
    return table[SYN_CROSSED[curve]] >= min_syn


def load_ci(path, windows, control):
    """Read the bootstrap bands and check that every curve on the figure has one."""
    if path is None:
        return None
    ci = pd.read_csv(path)
    ci["_key"] = ci["prefix"].map(ci_key)

    wanted = {(curve, start, finish)
              for start, finish in windows
              for curve in curve_names(control)}
    missing = wanted - set(ci["_key"].dropna())
    if missing:
        raise SystemExit("no confidence intervals for: "
                         + str(sorted(f"{c}_{s:g}-{f:g}" for c, s, f in missing))
                         + f"\n  the file has: {sorted(set(ci['prefix']))[:8]} ...")
    return ci


def band(ci, thresholds, curve, window, usable=None):
    """(x, lower, upper) of one bootstrap band, or None when there is no CI file.

    The band is blanked wherever the curve is, so a fill is never left hanging
    over a stretch where the line has been removed.
    """
    if ci is None:
        return None
    start, finish = window
    rows = ci[ci["_key"] == (curve, start, finish)].sort_values("row")
    index = rows["row"].to_numpy()
    # copy: to_numpy can hand back a read-only view of the frame
    lower = np.array(rows["lower"], dtype=float)
    upper = np.array(rows["upper"], dtype=float)

    if usable is not None:
        hidden = ~np.asarray(usable)[index]
        lower[hidden] = np.nan
        upper[hidden] = np.nan
    return thresholds[index], lower, upper


def style_panel(ax, xlabel="Частота X", ylabel="g(X)", labelsize=8, ticksize=7):
    ax.axhline(y=1, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel(xlabel, fontsize=labelsize)
    ax.set_ylabel(ylabel, fontsize=labelsize)
    ax.tick_params(labelsize=ticksize)
    ax.set_facecolor("white")
    ax.grid(True, color="#eeeeee")


def figure_title(label, prop_type, control, pseudocounts):
    mode = "контроль" if control else "обычный"
    pseudo = "с псевдокаунтами" if pseudocounts else "без псевдокаунтов"
    return f"{label} - {prop_type}, {mode}, {pseudo}"


def plot_windows_grid(windows, ci, control, title, output_path, min_syn=0):
    """One panel per window, epitope and non-epitope curves side by side."""
    ep_curve, nonep_curve = curve_names(control)
    linestyle = "--" if control else "-"
    n = len(windows)
    n_rows = -(-n // 2)

    fig, axes = plt.subplots(nrows=n_rows, ncols=2, figsize=(20, 5 * n_rows), dpi=300)
    axes = axes.flatten()

    for i, ((start, finish), tables) in enumerate(windows.items()):
        ax = axes[i]
        thresholds = tables[ep_curve]["threshold"].to_numpy()

        for curve, color, name in ((ep_curve, EP_COLOR, "ep"), (nonep_curve, NONEP_COLOR, "nonep")):
            usable = usable_points(tables[curve], curve, min_syn)
            ax.plot(thresholds, tables[curve]["ratio"].where(usable), color=color,
                    linewidth=1.8, label=name, linestyle=linestyle)
            interval = band(ci, thresholds, curve, (start, finish), usable)
            if interval:
                ax.fill_between(*interval, color=color, alpha=0.2, linewidth=0)

        # numbered relative to the last window, as in the notebook
        ax.set_title(f"({i - n + 2}) {start}–{finish}", fontsize=9)
        style_panel(ax)
        ax.legend(fontsize=8)

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def overlay_selection(windows, skip_baseline=True, skip=()):
    """Which windows the overlay draws: everything but the baseline and --skip_window."""
    skip = set(skip)
    return {window: tables for window, tables in windows.items()
            if window not in skip
            and not (skip_baseline and is_baseline(window, windows))}


def plot_overlay(windows, draw, ci, control, title, output_path,
                 colors=OVERLAY_COLORS, min_syn=0):
    """The chosen windows in one panel: epitope solid, non-epitope dashed, colour per window."""
    ep_curve, nonep_curve = curve_names(control)
    items = list(draw.items())

    fig, ax = plt.subplots(figsize=(14, 6), dpi=300)

    for i, ((start, finish), tables) in enumerate(items):
        color = colors[i % len(colors)]
        name = WINDOW_NAMES.get(i, f"{start}–{finish}")
        thresholds = tables[ep_curve]["threshold"].to_numpy()
        label_number = i - len(windows) + 2

        usable_ep = usable_points(tables[ep_curve], ep_curve, min_syn)
        usable_nonep = usable_points(tables[nonep_curve], nonep_curve, min_syn)

        ax.plot(thresholds, tables[ep_curve]["ratio"].where(usable_ep), color=color,
                linewidth=1.5, label=f"ep {name} ({label_number})")
        ax.plot(thresholds, tables[nonep_curve]["ratio"].where(usable_nonep), color=color,
                linewidth=1.5, linestyle="--", label=f"nonep {name} ({label_number})")

        interval = band(ci, thresholds, ep_curve, (start, finish), usable_ep)
        if interval:
            ax.fill_between(*interval, color=color, alpha=0.15, linewidth=0)
        interval = band(ci, thresholds, nonep_curve, (start, finish), usable_nonep)
        if interval:
            ax.fill_between(*interval, color=color, alpha=0.10, linewidth=0,
                            hatch="///", edgecolor=color)

    style_panel(ax, labelsize=10, ticksize=9)
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8, ncol=1, bbox_to_anchor=(1.01, 1), loc="upper left")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Plot propagator curves")
    parser.add_argument("input_dir", help="directory written by propagators.py")
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--ci", default=None,
                        help="long-format CSV with prefix, row, lower, upper; omit to draw no bands")
    parser.add_argument("--control", action="store_true",
                        help="compare against all synonymous mutations instead of the region's own")
    parser.add_argument("--label", default="", help="left part of the figure title")
    parser.add_argument("--prop_type", default="normal", help="title only; kept to match the notebook")
    parser.add_argument("--pseudocounts", action="store_true",
                        help="title only; pseudocounts are chosen when propagators.py is run")
    parser.add_argument("--overlay_all", action="store_true",
                        help="draw the whole-series window on the overlay as well")
    parser.add_argument("--skip_window", type=parse_window, action="append", dest="skip_windows",
                        metavar="START:FINISH", default=[],
                        help="leave this window out of the overlay; repeat for several")
    parser.add_argument("--min_syn", type=int, default=None,
                        help="hide thresholds that fewer than this many synonymous mutations "
                             f"crossed; default {MIN_SYN[False]} per site type, "
                             f"{MIN_SYN[True]} over the whole protein with --control. 0 disables")
    parser.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    windows = load_curves(args.input_dir)
    if not windows:
        raise SystemExit(f"no propagator CSVs found in {args.input_dir}")

    draw = overlay_selection(windows, skip_baseline=not args.overlay_all,
                             skip=args.skip_windows)
    print("windows found: " + ", ".join(
        f"{s:g}–{f:g}" + (" [baseline]" if is_baseline((s, f), windows) else "")
        for s, f in windows))
    print("overlay draws: " + ", ".join(f"{s:g}–{f:g}" for s, f in draw))

    min_syn = MIN_SYN[args.control] if args.min_syn is None else args.min_syn
    if min_syn:
        print(f"hiding thresholds with fewer than {min_syn} synonymous mutations crossed"
              + (" over the whole protein" if args.control else " in the site type"))
        for (start, finish), tables in windows.items():
            for curve in curve_names(args.control):
                hidden = int((~usable_points(tables[curve], curve, min_syn)).sum())
                if hidden:
                    print(f"  {curve} {start:g}–{finish:g}: {hidden} of "
                          f"{len(tables[curve])} thresholds hidden")

    ci = load_ci(args.ci, windows, args.control)
    title = figure_title(args.label, args.prop_type, args.control, args.pseudocounts)
    suffix = "control" if args.control else "normal"

    print("written", plot_windows_grid(
        windows, ci, args.control, title,
        output_dir / f"propagators_windows_{suffix}.{args.format}", min_syn))
    print("written", plot_overlay(
        windows, draw, ci, args.control, title,
        output_dir / f"propagators_overlay_{suffix}.{args.format}", min_syn=min_syn))


if __name__ == "__main__":
    main()