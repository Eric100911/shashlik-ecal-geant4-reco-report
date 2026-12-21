"""Compare v2.2 position maps on the original train/test shards."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code/analysis/reco"))
from calibration import HALF, position_terms, predict


TERMS = ("u_over_pitch", "sin_phi", "sin_2phi", "hinge_155", "hinge_170", "hinge_177")


def load_samples(folder):
    fields = ("particle", "beam", "split", "total_GeV", "raw_GeV",
              "xy_mm", "outer_fraction", "true_xy")
    with np.load(folder / "single.npz") as cache:
        return {key: cache[key] for key in fields}


def fit(design, target, scale, width):
    matrix = design.reshape(-1, len(TERMS))
    active = np.arange(len(TERMS)) < width
    matrix = matrix[:, active]
    rank = np.linalg.matrix_rank(matrix)
    if rank != active.sum():
        raise ValueError("Linearly dependent nonzero columns")
    result = least_squares(
        lambda beta: (matrix @ beta - target.ravel()) / scale,
        np.zeros(rank), jac=lambda beta: matrix / scale, loss="soft_l1",
    )
    if not result.success:
        raise ValueError(result.message)
    beta = np.zeros(len(TERMS))
    beta[active] = result.x
    return beta, active


def rmse(residual):
    return np.sqrt(np.mean(residual**2))


def delta_interval(pooled, independent, rng, repetitions):
    # One index per photon, with x and y carried together in its mean squared error.
    pooled_mse = np.mean(pooled**2, axis=1)
    independent_mse = np.mean(independent**2, axis=1)
    delta = []
    for start in range(0, repetitions, 128):
        index = rng.integers(len(pooled), size=(min(128, repetitions - start), len(pooled)))
        delta.extend(np.sqrt(independent_mse[index].mean(axis=1))
                     - np.sqrt(pooled_mse[index].mean(axis=1)))
    return np.quantile(delta, [0.025, 0.975])


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def compare(data, model, folder, repetitions):
    xy, truth = data["xy_mm"], data["true_xy"]
    terms = position_terms(xy)
    energy = data["total_GeV"]
    fiducial = (np.abs(truth) <= HALF).all(axis=1)
    measured = (data["raw_GeV"] > 0) & np.isfinite(xy).all(axis=1)
    rng = np.random.default_rng(225)
    stats, parameters, changes = [], [], []
    for beam, label in (("wideCone60mrad", "wide"), ("uniform_cone", "narrow")):
        photons = (data["beam"] == beam) & (data["particle"] == "gamma")
        train = photons & fiducial & measured & (data["split"] == "train")
        test = photons & fiducial & measured & (data["split"] == "test")
        scale = model["position_scale_mm"]
        # Narrow truth stays within 50 mm. Rare large centroids cannot constrain edges.
        width = len(TERMS) if label == "wide" else 3
        pooled, active = fit(terms[train], truth[train], scale, width)
        if label == "wide":
            np.testing.assert_allclose(pooled, model["position_separate"], atol=1e-4)
            assert train.sum() == model["n_wide_train"]
        _, joint = predict(model, data["raw_GeV"][test], xy[test], data["outer_fraction"][test])["joint"]
        estimates = {
            "raw": xy[test], "pooled": terms[test] @ pooled,
            "per_energy": np.empty_like(xy[test]),
            "v22_joint": joint,
        }
        if label == "narrow":
            estimates["wide_transfer"] = terms[test] @ model["position_separate"]
        for nominal in ("all", *np.unique(energy[photons])):
            select = np.ones(len(energy), dtype=bool) if nominal == "all" else energy == nominal
            trained = train & select
            tested = test & select
            if nominal == "all":
                beta, present = pooled, active
            else:
                beta, present = fit(terms[trained], truth[trained], scale, width)
                estimates["per_energy"][select[test]] = terms[tested] @ beta
            parameters.append({
                "beam": label, "energy_GeV": nominal,
                "train": int(trained.sum()), "rank": int(present.sum()),
                "max_train_abs_xy_mm": np.max(np.abs(xy[trained])),
                "max_train_true_r_mm": np.linalg.norm(truth[trained], axis=1).max(),
                **dict(zip(TERMS, np.where(present, beta, np.nan))),
            })
        for nominal in ("all", *np.unique(energy[photons])):
            select = np.ones(len(energy), dtype=bool) if nominal == "all" else energy == nominal
            seen = fiducial & photons & (data["split"] == "test") & select
            tested = test & select
            residuals = {
                method: estimate[select[test]] - truth[tested] for method, estimate in estimates.items()
            }
            for method, residual in residuals.items():
                bx, by = residual.mean(axis=0)
                rx, ry = np.sqrt(np.mean(residual**2, axis=0))
                stats.append({
                    "beam": label, "energy_GeV": nominal, "method": method,
                    "incident_test": int(seen.sum()), "measured_test": int(tested.sum()),
                    "bias_x_mm": bx, "bias_y_mm": by, "rmse_x_mm": rx, "rmse_y_mm": ry,
                    "pooled_rmse_mm": rmse(residual),
                })
            reference = residuals["pooled"]
            candidate = residuals["per_energy"]
            low, high = delta_interval(reference, candidate, rng, repetitions)
            changes.append({
                "beam": label, "energy_GeV": nominal,
                "delta_rmse_mm": rmse(candidate) - rmse(reference),
                "ci95_low_mm": low, "ci95_high_mm": high,
            })
    with (folder / "photon_validation.csv").open() as stream:
        source = {(row["true_GeV"], row["method"]): row for row in csv.DictReader(stream)
                  if row["region"] == "all"}
    for row in stats:
        method = {"raw": "energy_only", "pooled": "separate", "v22_joint": "joint"}.get(row["method"])
        if row["beam"] == "wide" and method:
            reference = source[str(row["energy_GeV"]), method]
            assert row["measured_test"] == int(reference["measured"])
            assert row["incident_test"] == int(reference["incident"])
            for ours, official in (("pooled_rmse_mm", "rmse_mm"),
                                   ("bias_x_mm", "bias_x_mm"), ("bias_y_mm", "bias_y_mm")):
                np.testing.assert_allclose(row[ours], float(reference[official]), atol=1e-6)
    return stats, parameters, changes


def plot(stats, changes, beam, output):
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.labelcolor": "#273746", "text.color": "#273746"})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                     layout="constrained", height_ratios=[2, 1])
    rows = [row for row in changes if row["beam"] == beam and row["energy_GeV"] != "all"]
    energies = [row["energy_GeV"] for row in rows]
    x = np.arange(len(energies))
    for method, label, color, marker in (
        ("raw", "Raw centroid", "#788691", "x"),
        ("pooled", "Pooled fit", "#17557a", "o"),
        ("per_energy", "Per-energy fit", "#be5228", "s"),
    ):
        values = [row["pooled_rmse_mm"] for row in stats if row["beam"] == beam
                  and row["method"] == method and row["energy_GeV"] != "all"]
        shift = {"raw": -0.12, "pooled": 0, "per_energy": 0.12}[method]
        top.plot(x + shift, values, marker, color=color, ms=8, label=label)
    delta = np.array([row["delta_rmse_mm"] for row in rows])
    low = np.array([row["ci95_low_mm"] for row in rows])
    high = np.array([row["ci95_high_mm"] for row in rows])
    bottom.axhline(0, color="#788691", lw=1)
    bottom.errorbar(x, delta, yerr=[delta-low, high-delta], fmt="s",
                    color="#be5228", ms=6, capsize=4)
    title = "Wide cone (60 mrad)" if beam == "wide" else "Narrow cone (10 mrad)"
    top.set(title=f"{title}  ·  Held-out photons", ylabel="Per-axis RMSE [mm]")
    top.legend(frameon=False, loc="upper right", ncols=3, fontsize=11)
    bottom.set(ylabel="RMSE difference [mm]", xlabel="Nominal photon energy [GeV]",
               xticks=x, xticklabels=energies)
    bottom.text(.98, .06, "Per-energy − pooled (paired 95% CI)", transform=bottom.transAxes,
                ha="right", va="bottom", fontsize=10)
    for ax in (top, bottom):
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.set_xlim(-.4, len(x)-.6)
    if beam == "wide":
        top.set_ylim(3, 8.9)
        bottom.set_ylim(-.15, .04)
    else:
        top.set_ylim(0, 8)
    fig.savefig(output / f"{beam}.pdf")
    fig.savefig(output / f"{beam}.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory with single.npz and reference results")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_samples(args.results)
    model = json.loads((args.results / "calibration.json").read_text())
    stats, parameters, changes = compare(data, model, args.results, 5000)
    for name, rows in (("validation", stats), ("coefficients", parameters), ("paired_delta", changes)):
        write_csv(args.output / f"{name}.csv", rows)
    for beam in ("wide", "narrow"):
        plot(stats, changes, beam, args.output)


if __name__ == "__main__":
    main()
