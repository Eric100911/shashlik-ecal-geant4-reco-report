"""Change only the per-cluster π⁰ threshold in the clean v2.2 reconstruction."""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code" / "analysis" / "reco"))

from pi0_clusters import HALF, PITCH, THRESHOLD, find_pairs
from pi0_mass import estimate, mass
from reconstruct import direction, evaluate

THRESHOLDS = (0, 25, 50, 100, 150, 200, 300, 500)


def scan(results):
    with np.load(results / "pi0.npz") as source:
        data = dict(source)
    with (results / "calibration.json").open() as source:
        model = json.load(source)
    with np.load(results / "single.npz") as photons:
        control = ((photons["particle"] == "gamma") & (photons["split"] == "test")
                   & (photons["beam"] == "uniform_cone") & (photons["total_GeV"] == 10)
                   & (np.abs(photons["true_xy"]) <= HALF).all(axis=1))
        plane = photons["plane_mev"][control]
    single_seed, single_weights, _ = find_pairs(plane)
    single_minimum = (single_weights * plane[:, None]).sum(axis=2).min(axis=1)
    single_pair = (single_seed >= 0).all(axis=1) & (single_minimum > 0)

    minimum = (1000 * data["raw_GeV"]).min(axis=1)
    has_pair = (data["seed"] >= 0).all(axis=1) & (minimum > 0)
    d = np.linalg.norm(data["xy_mm"][:, :, None] - data["true_xy"][:, None, :], axis=-1)
    worst = np.minimum(np.maximum(d[:, 0, 0], d[:, 1, 1]),
                       np.maximum(d[:, 0, 1], d[:, 1, 0]))
    inside = data["inside"].all(axis=1)
    can_match = inside & (worst < PITCH)

    rows = []
    with np.load(results / "pi0_masses.npz") as baseline:
        for threshold in THRESHOLDS:
            selected = has_pair & (minimum >= threshold)
            predictions = evaluate(model, data, selected)
            common = np.logical_and.reduce([
                (np.isfinite(energy) & (energy > 0)).all(axis=1)
                & np.isfinite(xy).all(axis=(1, 2))
                for energy, xy in predictions.values()
            ])
            use = selected.copy()
            use[selected] = common
            masses = {
                key: mass(1000 * energy[common], direction(xy[common]))
                for key, (energy, xy) in predictions.items()
            }
            matched = use & can_match
            if threshold == THRESHOLD:
                np.testing.assert_array_equal(selected, data["selected"])
                np.testing.assert_array_equal(use, baseline["valid_all"])
                np.testing.assert_array_equal(matched, baseline["matched"])
                for key, values in masses.items():
                    np.testing.assert_allclose(values, baseline[f"mass_{key}_MeV"][use])
            fake = np.count_nonzero(single_pair & (single_minimum >= threshold))
            row = dict(
                threshold_raw_MeV=threshold, generated=len(selected),
                geometrically_inside=int(inside.sum()), candidates=int(selected.sum()),
                common_valid=int(use.sum()), matched=int(matched.sum()),
                unmatched_or_outside=int((use & ~matched).sum()),
                candidate_retention_pct=100 * selected.mean(),
                match_given_inside_pct=100 * matched.sum() / inside.sum(),
                unmatched_or_outside_pct=100 * (use & ~matched).sum() / use.sum(),
                single_10GeV_test=len(plane), single_10GeV_fake_double=fake,
                single_10GeV_fake_double_pct=100 * fake / len(plane),
            )
            for key, values in masses.items():
                median, width = estimate(values)
                row[f"{key}_median_MeV"] = median
                row[f"{key}_w68_MeV"] = width
            rows.append(row)
    return rows


def plot(rows, output):
    # Focus on the five historical thresholds. The CSV includes stress tests.
    rows = [row for row in rows if 25 <= row["threshold_raw_MeV"] <= 200]
    x = [row["threshold_raw_MeV"] for row in rows]
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4), sharex=True)
    series = (
        ("candidate_retention_pct", "Generated π⁰ retained (%)", "#087f8c", ".2f"),
        ("separate_w68_MeV", r"Separate calibration: $w_{68}$ (MeV)", "#4e6496", ".2f"),
        ("unmatched_or_outside", "π⁰ candidates without a match", "#a44139", "d"),
        ("single_10GeV_fake_double", "Two clusters per 1,000 single γ", "#a44139", "d"),
    )
    for ax, (key, title, color, fmt) in zip(axes.flat, series):
        y = [row[key] for row in rows]
        ax.axvline(THRESHOLD, color="#555555", ls=":", lw=1.2)
        ax.plot(x, y, "o-", color=color, ms=5, lw=2)
        point = y[x.index(THRESHOLD)]
        ax.annotate(format(point, fmt), (THRESHOLD, point), xytext=(6, 7),
                    textcoords="offset points", color=color, weight="bold")
        ax.set_title(title, fontsize=11, loc="left", pad=7)
        ax.grid(axis="y", color="#e4e8ec", linewidth=0.7)
        ax.set_xticks(x)
        ax.margins(y=0.13)
    fig.supxlabel("Minimum raw PS + ECAL energy per cluster (MeV)", fontsize=11, y=0.025)
    fig.subplots_adjust(left=0.092, right=0.965, bottom=0.18, top=0.91,
                        wspace=0.33, hspace=0.45)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Clean v2.2 reconstruction results directory")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    rows = scan(args.results)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "scan.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.output / "scan.pdf")


if __name__ == "__main__":
    main()
