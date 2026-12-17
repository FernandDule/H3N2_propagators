"""Frequency propagators for synonymous and non-synonymous mutations.

For a series of frequency thresholds X the script counts, inside a time window,
how many mutations were at risk of crossing X for the first time and how many
actually crossed it, separately for synonymous and non-synonymous mutations
inside and outside the antigenic epitopes. The ratio

    g(X) = (crossed_nonsyn / at_risk_nonsyn) / (crossed_syn / at_risk_syn)

is above one under positive selection and below one under negative selection.

"At risk" is recomputed at every threshold: a mutation counts only if it had
not already exceeded X before the window started, so the denominator grows
with X. This is not the G(X) = m(X)/m(0) of Meijers et al. 2024, whose
denominator is the total number of mutations, so the two are not comparable.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = ("syn_ep", "nonsyn_ep", "syn_nonep", "nonsyn_nonep")

# written as floats so the output file names match earlier runs:
# str(2018.00) is '2018.0', but str(0) is '0'
# DEFAULT_WINDOWS = [(2018.00, 2020.42), (2020.50, 2022.92), (2022.93, 2025.35), (0, 2026)]
DEFAULT_WINDOWS = [(2018.00, 2020.5), (2020.51, 2023.00), (2023.01, 2025.5), (0, 2026)]


def class_counts(subset, pseudocounts=False):
    ep = subset["is_ep"].astype(bool)
    syn = subset["is_syn"].astype(bool)
    offset = 1 if pseudocounts else 0
    return {
        "syn_ep": int((ep & syn).sum()) + offset,
        "nonsyn_ep": int((ep & ~syn).sum()) + offset,
        "syn_nonep": int((~ep & syn).sum()) + offset,
        "nonsyn_nonep": int((~ep & ~syn).sum()) + offset,
    }


def window_state(data, freq_cols, start, finish):
    """Per-mutation state in one window: the two maxima and whether it existed.

    Shared by the counts behind the propagator curves and by any listing of the
    mutations themselves, so the two can never drift apart.
    """
    cols_before = [c for c in freq_cols if c < start]
    cols_window = [c for c in freq_cols if start <= c <= finish]

    table = data.copy()
    # rounded to the step of the threshold grid, so a maximum and a threshold
    # denoting the same frequency compare as equal
    table["max_in_window"] = table[cols_window].max(axis=1).round(2)

    # the window always has an end, so this holds whether or not anything
    # precedes it; a mutation that never crossed the threshold has birth NaN
    # and the comparison drops it
    birth = pd.to_numeric(table["birth"], errors="coerce")
    born_before_finish = birth < cols_window[-1]

    if cols_before:
        table["max_before_window"] = table[cols_before].max(axis=1).round(2)
        death = pd.to_numeric(table["death"], errors="coerce")
        not_died_before = death.isna() | (death > cols_window[0])
    else:
        # nothing precedes the window, so nothing can have died before it
        table["max_before_window"] = 0.0
        not_died_before = pd.Series(True, index=table.index)

    table["existed_in_window"] = born_before_finish & not_died_before
    return table


def at_risk_and_crossed(table, threshold):
    """Masks of the mutations at risk of crossing the threshold and of those that did."""
    at_risk = (table["max_before_window"] < threshold) & table["existed_in_window"]
    return at_risk, at_risk & (table["max_in_window"] >= threshold)


def count_by_threshold(data, freq_cols, start, finish, thresholds, pseudocounts=False):
    """Count mutations at risk and mutations that crossed, per threshold."""
    table = window_state(data, freq_cols, start, finish)

    rows = []
    for threshold in thresholds:
        at_risk, crossed = at_risk_and_crossed(table, threshold)

        row = {"threshold": threshold}
        row.update({f"at_risk_{k}": v for k, v in class_counts(table[at_risk], pseudocounts).items()})
        row.update({f"crossed_{k}": v for k, v in class_counts(table[crossed], pseudocounts).items()})
        rows.append(row)

    return pd.DataFrame(rows)


def _ratio(numerator, denominator):
    result = np.full(len(numerator), np.nan)
    valid = (denominator != 0) & ~np.isnan(denominator) & ~np.isnan(numerator)
    np.divide(numerator, denominator, out=result, where=valid)
    return result


def _fraction(counts, category):
    return _ratio(
        counts[f"crossed_{category}"].to_numpy(dtype=float),
        counts[f"at_risk_{category}"].to_numpy(dtype=float),
    )


def propagator_ratios(counts):
    """Four propagator curves: epitope and non-epitope, each against two baselines.

    'ep' and 'nonep' compare non-synonymous against synonymous mutations of the
    same region; the '_control' curves use the synonymous mutations of the whole
    protein instead, which is less noisy at high thresholds.
    """
    syn_all_crossed = (counts["crossed_syn_ep"] + counts["crossed_syn_nonep"]).to_numpy(float)
    syn_all_at_risk = (counts["at_risk_syn_ep"] + counts["at_risk_syn_nonep"]).to_numpy(float)
    syn_all = _ratio(syn_all_crossed, syn_all_at_risk)

    curves = {
        "ep": ("nonsyn_ep", _fraction(counts, "syn_ep"), "syn_ep"),
        "nonep": ("nonsyn_nonep", _fraction(counts, "syn_nonep"), "syn_nonep"),
        "ep_control": ("nonsyn_ep", syn_all, "syn_all"),
        "nonep_control": ("nonsyn_nonep", syn_all, "syn_all"),
    }

    tables = {}
    for name, (nonsyn_category, syn_fraction, syn_label) in curves.items():
        nonsyn_fraction = _fraction(counts, nonsyn_category)
        table = pd.DataFrame({
            "threshold": counts["threshold"],
            "nonsyn_fraction": nonsyn_fraction,
            "syn_fraction": syn_fraction,
            "ratio": _ratio(nonsyn_fraction, syn_fraction),
            f"crossed_{nonsyn_category}": counts[f"crossed_{nonsyn_category}"],
            f"at_risk_{nonsyn_category}": counts[f"at_risk_{nonsyn_category}"],
        })
        if syn_label == "syn_all":
            table["crossed_syn_all"] = syn_all_crossed.astype(int)
            table["at_risk_syn_all"] = syn_all_at_risk.astype(int)
        else:
            table[f"crossed_{syn_label}"] = counts[f"crossed_{syn_label}"]
            table[f"at_risk_{syn_label}"] = counts[f"at_risk_{syn_label}"]
        tables[name] = table
    return tables


def load_frequencies(path, min_peak_year=2015):
    data = pd.read_csv(path)

    renamed = []
    for column in data.columns:
        try:
            renamed.append(float(column))
        except ValueError:
            renamed.append(column)
    data.columns = renamed

    freq_cols = sorted(c for c in data.columns if isinstance(c, float))

    if min_peak_year is not None:
        peak = pd.to_numeric(data["max_column"], errors="coerce")
        data = data[peak >= min_peak_year].copy()

    return data, freq_cols


def parse_window(text):
    start, _, finish = text.partition(":")
    if not finish:
        raise argparse.ArgumentTypeError(f"window must look like 'start:finish', got {text!r}")
    return float(start), float(finish)


def propagators(freqs, output_dir=".", windows=tuple(DEFAULT_WINDOWS), min_peak_year=2015,
                threshold_step=0.01, pseudocounts=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data, freq_cols = load_frequencies(freqs, min_peak_year=min_peak_year)
    thresholds = np.round(np.arange(0.0, 1.0 + threshold_step / 2, threshold_step), 10)

    died_after_five_percent = (
        data["death"].notna() & (pd.to_numeric(data["max_freq"], errors="coerce") >= 0.05)
    ).sum()
    print(f"Mutations loaded: {len(data)}")
    print(f"Died after reaching 5%: {died_after_five_percent}")

    for start, finish in windows:
        print(f"Window {start} - {finish}")
        counts = count_by_threshold(data, freq_cols, start, finish, thresholds, pseudocounts)
        for name, table in propagator_ratios(counts).items():
            table.to_csv(output_dir / f"{name}_{start}-{finish}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description="Calculate frequency propagators")
    parser.add_argument("frequences", help="CSV table with frequencies")
    parser.add_argument("--output_dir", default=".")
    parser.add_argument(
        "--window", type=parse_window, action="append", dest="windows", metavar="START:FINISH",
        help="time window; repeat the option for several windows",
    )
    parser.add_argument(
        "--min_peak_year", type=float, default=2015,
        help="drop mutations whose maximum falls before this time point",
    )
    parser.add_argument("--all_peaks", action="store_true", help="keep mutations whenever they peaked")
    parser.add_argument("--threshold_step", type=float, default=0.01)
    parser.add_argument(
        "--pseudocounts", action="store_true",
        help="add one to every class count, so the ratio stays defined at high thresholds",
    )
    args = parser.parse_args()

    propagators(
        freqs=args.frequences,
        output_dir=args.output_dir,
        windows=args.windows or DEFAULT_WINDOWS,
        min_peak_year=None if args.all_peaks else args.min_peak_year,
        threshold_step=args.threshold_step,
        pseudocounts=args.pseudocounts,
    )


if __name__ == "__main__":
    main()