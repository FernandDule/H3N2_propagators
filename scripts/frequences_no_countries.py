"""Clade frequency trajectories without incidence weighting.

Equations (1) and (2) of Meijers et al. 2024 taken literally:

    x_i(t) = w(t - t_i) / sum_j w(t - t_j),   w(tau) = exp(-tau^4 / 4 sigma^2)
    x^a(t) = sum_{i in a} x_i(t)

Every isolate is normalised against every other isolate, not against the other
isolates of its own country, so a clade's frequency is its share of the whole
sampled population. The incidence table plays no part and is not read.

    python clade_frequences.py clades_table.csv metadata.csv --output_dir out --weeks
"""

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

RESOLUTION_STEPS = {
    "trimester": 0.25,
    "semester": 0.5,
    "year": 1.0,
    "month": 1 / 12,
    "week": 1 / 52,
}

# Antigenic epitopes of influenza A(H3N2) HA, in H3 numbering.
EPITOPE_A = [122, 124, 126, 130, 131, 132, 133, 135, 137, 138, 140, 142, 143, 144, 145, 146, 150, 152, 168]
EPITOPE_B = [128, 129, 155, 156, 157, 158, 159, 160, 163, 165, 186, 187, 188, 189, 190, 192, 193, 194, 196, 197, 198]
EPITOPE_C = [44, 45, 46, 47, 48, 50, 51, 53, 54, 273, 275, 276, 278, 279, 280, 294, 297, 299, 300, 304, 305, 307, 308, 309, 310, 311, 312]
EPITOPE_D = [96, 102, 103, 117, 121, 167, 170, 171, 172, 173, 174, 175, 176, 177, 179, 182, 201, 203, 207, 208, 209, 212, 213, 214, 215, 216, 217, 218, 219, 226, 227, 228, 229, 230, 238, 240, 242, 244, 246, 247, 248]
EPITOPE_E = [57, 59, 62, 63, 67, 75, 78, 80, 81, 82, 83, 86, 87, 88, 91, 92, 94, 109, 260, 261, 262, 265]

# mutation labels are numbered from the start of the CDS, which includes the
# 16-residue signal peptide, so H3 numbering is shifted by 16
SIGNAL_PEPTIDE_LENGTH = 16


def resolve_resolution(trimesters=False, semesters=False, years=False, months=False, weeks=False):
    for selected, name in (
        (trimesters, "trimester"),
        (semesters, "semester"),
        (years, "year"),
        (months, "month"),
        (weeks, "week"),
    ):
        if selected:
            return name, RESOLUTION_STEPS[name]
    raise ValueError("pass one of --trimesters, --semesters, --years, --months, --weeks")


def build_timeframe(dates, step):
    # np.arange(start, stop + step, step) would emit one extra point past the
    # end of the data, where every trajectory reads zero and every
    # still-circulating mutation looks dead
    start = float(dates[dates > 2000].min())
    stop = float(dates.max())
    n_points = int(round((stop - start) / step)) + 1
    return start + np.arange(n_points) * step


def trim_sem_year(row):
    if isinstance(row["Collection_Date"], str):
        date = pd.to_datetime(row["Collection_Date"])
        numeric_date = date.year + (date.timetuple().tm_yday - 1) / 365
    else:
        numeric_date = row["Collection_Date"]

    year = int(numeric_date)
    fraction = numeric_date - year

    if fraction < 0.25:
        trimester, semester = 0.25, 0.5
    elif fraction < 0.5:
        trimester, semester = 0.5, 0.5
    elif fraction < 0.75:
        trimester, semester = 0.75, 1.0
    else:
        trimester, semester = 1.0, 1.0

    if fraction < 0.3:
        season = f"{year - 1}NH"
    elif fraction < 0.75:
        season = f"{year}SH"
    else:
        season = f"{year}NH"

    month = min(int(fraction * 12) + 1, 12)
    week = min(int(fraction * 52) + 1, 52)

    return (
        year + trimester,
        year + semester,
        year,
        season,
        round(year + month / 12, 10),
        round(year + week / 52, 10),
    )


def filter_countries(meta, only_countries=(), exclude_countries=()):
    """Keep or drop whole countries.

    An unrecognised name is reported rather than ignored: a typo in
    --exclude_countries would otherwise drop nothing and the run would quietly
    include the country it was meant to leave out.
    """
    present = set(meta["Country"])
    unknown = (set(only_countries) | set(exclude_countries)) - present
    if unknown:
        raise SystemExit(f"not in the metadata: {sorted(unknown)}; present: {sorted(present)}")

    before = len(meta)
    if only_countries:
        meta = meta[meta["Country"].isin(set(only_countries))]
    if exclude_countries:
        meta = meta[~meta["Country"].isin(set(exclude_countries))]
    if len(meta) != before:
        print(f"Sequences kept after the country filter: {len(meta)} of {before}")
    return meta


def isolate_weights(dates, timeframe, num=45, power=4):
    """Per-isolate frequencies x_i(t) and the effective sequence count sum_j w(t - t_j)."""
    sigma = num / 365.0
    tau = timeframe[np.newaxis, :] - dates[:, np.newaxis]
    log_weights = -(tau**power) / (4 * sigma**2)

    # shift by the per-column maximum before exponentiating: the kernel
    # underflows to zero a few years away from any sequence and the ratio
    # would otherwise be 0/0
    column_max = log_weights.max(axis=0)[np.newaxis, :]
    shifted = np.exp(log_weights - column_max)
    totals = shifted.sum(axis=0)[np.newaxis, :]

    weights = (shifted / totals).astype(np.float32)
    effective = (shifted.sum(axis=0) * np.exp(column_max[0])).astype(float)
    return weights, effective


def clade_trajectories(clades, weights, isolate_index, timeframe, exclude_nodes=()):
    exclude_nodes = set(exclude_nodes)
    if exclude_nodes:
        clades = clades[~clades["ID"].isin(exclude_nodes)].copy()

    trajectories = np.zeros((len(clades), len(timeframe)), dtype=np.float32)

    for position, (_, row) in enumerate(
        tqdm(clades.iterrows(), total=len(clades), desc="Clade frequencies")
    ):
        members = ast.literal_eval(row["kladochka"])
        indices = [isolate_index[name] for name in map(str.strip, members) if name in isolate_index]
        if indices:
            trajectories[position] = weights[np.asarray(indices, dtype=int)].sum(axis=0)

    table = pd.DataFrame(trajectories, columns=timeframe)
    table.insert(0, "nucmutation", clades["mutation"].to_numpy())
    table.insert(0, "akmutation", clades["akmutation"].to_numpy())
    table.insert(0, "root_isolate", clades["ID"].to_numpy())
    return table


def frequency_columns(data):
    meta_cols = {"root_isolate", "akmutation", "nucmutation", "country"}
    cols = [
        c for c in data.columns
        if c not in meta_cols and str(c).replace(".", "").replace("-", "").isdigit()
    ]
    return sorted(cols, key=float)


def assign_epitopes(data, threshold=1e-7):
    """Annotate every mutation with epitope status, synonymy, birth and death."""
    epitopes = {
        position + SIGNAL_PEPTIDE_LENGTH
        for position in EPITOPE_A + EPITOPE_B + EPITOPE_C + EPITOPE_D + EPITOPE_E
    }

    freq_cols = frequency_columns(data)
    data = data.copy()
    values = data[freq_cols].values.astype(np.float32)
    columns = np.array(freq_cols)

    max_freq = values.max(axis=1)
    data["max_freq"] = max_freq
    # first time point reaching the maximum, with a tolerance: on a flat
    # trajectory plain argmax picks an arbitrary column out of float32 noise
    reaches_max = values >= max_freq[:, np.newaxis] - 1e-6
    data["max_column"] = columns[reaches_max.argmax(axis=1)]
    data["positions"] = data["akmutation"].str[1:-1]
    numeric = data["positions"].str.isnumeric()
    data["is_ep"] = False
    data.loc[numeric, "is_ep"] = data.loc[numeric, "positions"].astype(int).isin(epitopes)
    data["is_syn"] = data["akmutation"].str[0] == data["akmutation"].str[-1]

    present = values >= threshold
    absent = values <= threshold
    n_points = values.shape[1]
    positions = np.arange(n_points)

    # birth: first column at or above the threshold
    has_birth = present.any(axis=1)
    data["birth"] = np.where(has_birth, columns[present.argmax(axis=1)], None)

    # death: last present column lying before the last absent one
    has_absent = absent.any(axis=1)
    last_absent = n_points - 1 - absent[:, ::-1].argmax(axis=1)
    before_last_absent = present & (positions[np.newaxis, :] < last_absent[:, np.newaxis])
    has_death = before_last_absent.any(axis=1)
    death_idx = n_points - 1 - before_last_absent[:, ::-1].argmax(axis=1)
    data["death"] = np.where(has_absent & has_death, columns[death_idx], None)

    return data


def calculate_frequences(
    clades,
    metadata,
    trimesters=False,
    semesters=False,
    years=False,
    months=False,
    weeks=False,
    sigma=45,
    threshold=1e-7,
    exclude_nodes=(),
    exclude_countries=(),
    only_countries=(),
    min_effective=0.0,
    output_dir=".",
):
    tqdm.pandas()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    date_col, step = resolve_resolution(trimesters, semesters, years, months, weeks)

    meta = pd.read_csv(metadata)
    meta[["trimester", "semester", "year", "epid_season", "month", "week"]] = (
        meta.progress_apply(trim_sem_year, axis=1, result_type="expand")
    )

    if only_countries or exclude_countries:
        meta = filter_countries(meta, only_countries, exclude_countries)

    dates = np.asarray(meta[date_col], dtype=float)
    timeframe = build_timeframe(dates, step)
    print(f"Isolates: {len(meta)}   time points: {len(timeframe)}")

    weights, effective = isolate_weights(dates, timeframe, num=sigma)
    isolate_index = {name: i for i, name in enumerate(meta["Isolate_Id"])}

    table = clade_trajectories(
        pd.read_csv(clades), weights, isolate_index, timeframe, exclude_nodes=exclude_nodes
    )

    if min_effective > 0:
        # blank the columns that rest on almost no data, rather than letting a
        # single isolate define a frequency of 1.0 there
        blanked = [c for c, drop in zip(timeframe, effective < min_effective) if drop]
        if blanked:
            table[blanked] = 0.0
            print(f"Blanked {len(blanked)} time points below --min_effective")

    final = assign_epitopes(table, threshold=threshold)

    pd.DataFrame({"time": timeframe, "effective_sequences": effective}).to_csv(
        output_dir / "effective_sequences.csv", index=False
    )

    output_file = output_dir / "frequences.csv"
    final.to_csv(output_file, index=False)
    print(f"written {output_file}")
    return output_file


def main():
    parser = argparse.ArgumentParser(description="Clade frequencies without incidence weighting")
    parser.add_argument("clades_table", help="CSV table with clades per mutation")
    parser.add_argument("metadata", help="CSV table with sequence metadata")
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--threshold", type=float, default=1e-7, help="birth/death threshold")
    parser.add_argument("--exclude_nodes", nargs="*", default=[])
    parser.add_argument("--exclude_countries", nargs="*", default=[],
                        help="drop these countries from the analysis entirely")
    parser.add_argument("--only_countries", nargs="*", default=[],
                        help="restrict the analysis to these countries")
    parser.add_argument(
        "--min_effective", type=float, default=0.0,
        help="blank time points whose effective sequence count is below this; 0 disables",
    )
    parser.add_argument("--trimesters", action="store_true")
    parser.add_argument("--semesters", action="store_true")
    parser.add_argument("--years", action="store_true")
    parser.add_argument("--months", action="store_true")
    parser.add_argument("--weeks", action="store_true")
    parser.add_argument("--num", type=int, default=45, help="sigma, in days")
    args = parser.parse_args()

    calculate_frequences(
        clades=args.clades_table,
        metadata=args.metadata,
        trimesters=args.trimesters,
        semesters=args.semesters,
        years=args.years,
        months=args.months,
        weeks=args.weeks,
        sigma=args.num,
        threshold=args.threshold,
        exclude_nodes=args.exclude_nodes,
        exclude_countries=args.exclude_countries,
        only_countries=args.only_countries,
        min_effective=args.min_effective,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()