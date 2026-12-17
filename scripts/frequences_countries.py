"""Global frequency trajectories of mutations, weighted by incidence.

Follows the incidence tracking scheme of Meijers et al. 2024:

    N_r(t) = sum_i w(t - t_i)           weighted sequence count in region r
    x_r(t) = clade weight / N_r(t)      clade frequency inside region r
    x(t)   = sum_r I_r(t) x_r(t) / sum_r I_r(t)
"""

import argparse
import ast
import gc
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

# below this many effective sequences a regional frequency is too noisy to use
MIN_SEQUENCES = 1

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
    # end of the data, where there is no incidence and every mutation looks dead
    start = float(dates[dates > 2000].min())
    stop = float(dates.max())
    n_points = int(round((stop - start) / step)) + 1
    return start + np.arange(n_points) * step


def aggregate_incidence(selected_data, group_col):
    data = pd.read_csv(selected_data, low_memory=False).dropna(subset=["numeric_date"])

    numeric_date = data["numeric_date"].astype(float)
    year = numeric_date.astype(int)
    fraction = numeric_date - year

    # same binning as trim_sem_year, so both tables land on identical grid values
    data["trimester"] = year + np.where(
        fraction < 0.25, 0.25, np.where(fraction < 0.5, 0.5, np.where(fraction < 0.75, 0.75, 1.0))
    )
    data["semester"] = year + np.where(fraction < 0.5, 0.5, 1.0)
    data["year"] = year
    data["month"] = (year + ((fraction * 12).astype(int) + 1).clip(1, 12) / 12).round(10)
    data["week"] = (year + ((fraction * 52).astype(int) + 1).clip(1, 52) / 52).round(10)

    return (
        data.groupby([group_col, "COUNTRY_AREA_TERRITORY"])
        .agg(
            collected=("SPEC_PROCESSED_NB", "sum"),
            INF_A=("INF_A", "sum"),
            H3N2=("AH3", "sum"),
            H1N1=("AH1", "sum"),
            INF_ALL=("INF_ALL", "sum"),
        )
        .reset_index()
    )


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


def calculate_N(df, timeframe, date_col, num=45, power=4):
    """Weighted sequence count N_r(t) per country, kernel exp(-tau^4 / 4 sigma^2)."""
    sigma = num / 365
    dates = np.asarray(df[date_col], dtype=float)
    counts = {}

    for country in tqdm(df["Country"].unique(), desc="Computing sequence counts"):
        country_dates = dates[df["Country"].values == country]
        tau = timeframe[np.newaxis, :] - country_dates[:, np.newaxis]
        counts[country] = np.exp(-(tau**power) / (4 * sigma**2)).sum(axis=0)

    return counts


def align_incidence(incidence, timeframe, date_col, countries, value_col="H3N2"):
    grid = np.round(timeframe, 6)
    incidence = incidence.copy()
    incidence[date_col] = incidence[date_col].round(6)

    aligned = {}
    for country in countries:
        rows = incidence[incidence["COUNTRY_AREA_TERRITORY"] == country]
        aligned[country] = (
            rows.drop_duplicates(subset=date_col)
            .set_index(date_col)[value_col]
            .reindex(grid, fill_value=0)
            .to_numpy(dtype=float)
        )
    return aligned


def make_table_w(df, timeframe, date_col, num=45, power=4):
    """Per-isolate weights, normalised to sum to one within each country."""
    sigma = num / 365
    dates = np.asarray(df[date_col], dtype=float)
    chunks = []

    for country in tqdm(df["Country"].unique(), desc="Computing weights"):
        mask = df["Country"].values == country
        tau = timeframe[np.newaxis, :] - dates[mask][:, np.newaxis]

        # shift by the per-column maximum before exponentiating: the kernel
        # underflows to zero several months away from any sequence
        log_weights = -(tau**power) / (4 * sigma**2)
        shifted = np.exp(log_weights - log_weights.max(axis=0)[np.newaxis, :])
        normalized = (shifted / shifted.sum(axis=0)[np.newaxis, :]).astype(np.float32)

        chunks.append(
            pd.DataFrame(
                normalized,
                index=pd.MultiIndex.from_arrays(
                    [df[mask]["Country"], df[mask]["Isolate_Id"]],
                    names=["Country", "Isolate_Id"],
                ),
                columns=timeframe,
            )
        )

    return pd.concat(chunks)


def calculate_frequences_by_country(clades, frequences, exclude_nodes=(), output_dir="."):
    """Sum the isolate weights of each clade, separately for every country."""
    exclude_nodes = set(exclude_nodes)
    if exclude_nodes:
        clades = clades[~clades["ID"].isin(exclude_nodes)].copy()

    countries = frequences.index.get_level_values("Country").unique()
    dates = frequences.columns
    all_isolates = frequences.index.get_level_values("Isolate_Id")
    all_countries = frequences.index.get_level_values("Country")
    isolate_to_idx = {iso: i for i, iso in enumerate(all_isolates)}
    weights = frequences.values.astype(np.float32)

    output_path = Path(output_dir) / "frequences_by_country_tmp.csv"
    # written in append mode below, so a leftover file from a crashed run would
    # otherwise be mixed into the results
    if output_path.exists():
        output_path.unlink()
    first_chunk = True

    for _, row in tqdm(clades.iterrows(), total=len(clades), desc="Clade frequencies"):
        clade = ast.literal_eval(row["kladochka"])
        indices = np.array(
            sorted({isolate_to_idx[name] for name in map(str.strip, clade) if name in isolate_to_idx}),
            dtype=int,
        )

        meta = {
            "root_isolate": row["ID"],
            "akmutation": row["akmutation"],
            "nucmutation": row["mutation"],
        }
        clade_weights = weights[indices, :]
        clade_countries = all_countries[indices]

        rows = []
        for country in countries:
            totals = clade_weights[clade_countries == country].sum(axis=0)
            rows.append({**meta, "country": country, **dict(zip(dates, totals))})

        pd.DataFrame(rows).to_csv(output_path, mode="a", header=first_chunk, index=False)
        first_chunk = False

    return pd.read_csv(output_path)


def frequency_columns(data):
    meta_cols = {"root_isolate", "akmutation", "nucmutation", "country"}
    cols = [
        c for c in data.columns
        if c not in meta_cols and str(c).replace(".", "").replace("-", "").isdigit()
    ]
    return sorted(cols, key=float)


def calculate_x(data, weights):
    """Numerator sum_r m_r(t) x_r(t), with m_r = I_r / N_r."""
    freq_cols = frequency_columns(data)
    result = data.copy()

    weight_matrix = np.zeros((len(result), len(freq_cols)), dtype=np.float32)
    for country, values in weights.items():
        weight_matrix[(result["country"] == country).values, :] = values.astype(np.float32)

    result[freq_cols] = (result[freq_cols].values.astype(np.float32) * weight_matrix).astype(np.float32)
    del weight_matrix

    return (
        result.groupby(["root_isolate", "akmutation", "nucmutation"], sort=False)[freq_cols]
        .sum()
        .reset_index()
    )


def calculate_global(weights, timeframe):
    """Normalisation m(t) = sum_r m_r(t), over the same countries as the numerator."""
    total = np.zeros(len(timeframe))
    for values in weights.values():
        total += values
    return total


def calculate_x_final(data, normalisation):
    freq_cols = frequency_columns(data)
    result = data.copy()
    denominator = normalisation.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        result[freq_cols] = np.where(
            denominator[np.newaxis, :] == 0,
            0,
            result[freq_cols].values / denominator[np.newaxis, :],
        ).astype(np.float32)
    return result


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


def calculate_frequences_submerged(
    clades,
    selected_data,
    metadata,
    trimesters=False,
    semesters=False,
    years=False,
    months=False,
    weeks=False,
    sigma=45,
    threshold=1e-7,
    exclude_countries=(),
    only_countries=(),
    exclude_nodes=(),
    output_dir=".",
    country_other=False,
    keep_by_country=False,
):
    tqdm.pandas()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    date_col, step = resolve_resolution(trimesters, semesters, years, months, weeks)

    metadata = pd.read_csv(metadata)
    metadata[["trimester", "semester", "year", "epid_season", "month", "week"]] = (
        metadata.progress_apply(trim_sem_year, axis=1, result_type="expand")
    )

    metadata = filter_countries(metadata, only_countries, exclude_countries)

    # one grid for everything: sequence counts, weights and incidence
    timeframe = build_timeframe(np.asarray(metadata[date_col], dtype=float), step)

    incidence_table = aggregate_incidence(selected_data, group_col=date_col)
    sequence_counts = calculate_N(metadata, timeframe, date_col, num=sigma)
    incidence = align_incidence(incidence_table, timeframe, date_col, sequence_counts.keys())

    if country_other and "Other" in sequence_counts:
        incidence["Other"] = sequence_counts["Other"].copy()

    # m_r(t) = I_r(t) / N_r(t). The mask is applied to m_r itself, so the same
    # countries enter the numerator and the denominator.
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = {
            country: np.where(
                sequence_counts[country] < MIN_SEQUENCES, 0.0, values / sequence_counts[country]
            )
            for country, values in incidence.items()
        }

    weight_table = make_table_w(metadata, timeframe, date_col, num=sigma)
    data = calculate_frequences_by_country(
        pd.read_csv(clades), weight_table, exclude_nodes=exclude_nodes, output_dir=output_dir
    )
    del weight_table
    gc.collect()

    numerator = calculate_x(data, weights)
    del data
    gc.collect()

    frequences = calculate_x_final(numerator, calculate_global(weights, timeframe))
    del numerator
    gc.collect()

    final = assign_epitopes(frequences, threshold=threshold)

    # N_r(t): small, and the only way to tell a real regional frequency from one
    # resting on a couple of sequences
    pd.DataFrame(sequence_counts, index=timeframe).rename_axis("time").to_csv(
        output_dir / "sequence_counts_by_country.csv")

    tmp_file = output_dir / "frequences_by_country_tmp.csv"
    if tmp_file.exists():
        if keep_by_country:
            # the clade weights of make_table_w are normalised within a country,
            # so these rows are the regional frequencies x_r(t)
            tmp_file.replace(output_dir / "frequences_by_country.csv")
        else:
            tmp_file.unlink()

    name = "frequences_countries_other.csv" if country_other else "frequences_countries.csv"
    output_file = output_dir / name
    final.to_csv(output_file, index=False)
    return output_file


def main():
    parser = argparse.ArgumentParser(description="Calculate global mutation frequencies")
    parser.add_argument("incidence", help="CSV table with incidence")
    parser.add_argument("clades_table", help="CSV table with clades per mutation")
    parser.add_argument("metadata", help="CSV table with sequence metadata")
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--threshold", type=float, default=1e-7, help="birth/death threshold")
    parser.add_argument("--only_countries", nargs="*", default=[])
    parser.add_argument("--exclude_countries", nargs="*", default=[])
    parser.add_argument("--exclude_nodes", nargs="*", default=[])
    parser.add_argument("--trimesters", action="store_true")
    parser.add_argument("--semesters", action="store_true")
    parser.add_argument("--years", action="store_true")
    parser.add_argument("--months", action="store_true")
    parser.add_argument("--weeks", action="store_true")
    parser.add_argument("--country_other", action="store_true")
    parser.add_argument("--keep_by_country", action="store_true",
                        help="keep the per-country frequencies; the file is "
                             "mutations x countries x time points, so it gets large")
    parser.add_argument("--num", type=int, default=45, help="sigma, in days")
    args = parser.parse_args()

    calculate_frequences_submerged(
        clades=args.clades_table,
        selected_data=args.incidence,
        metadata=args.metadata,
        trimesters=args.trimesters,
        semesters=args.semesters,
        years=args.years,
        months=args.months,
        weeks=args.weeks,
        sigma=args.num,
        threshold=args.threshold,
        exclude_countries=args.exclude_countries,
        only_countries=args.only_countries,
        exclude_nodes=args.exclude_nodes,
        output_dir=args.output_dir,
        country_other=args.country_other,
        keep_by_country=args.keep_by_country,
    )


if __name__ == "__main__":
    main()