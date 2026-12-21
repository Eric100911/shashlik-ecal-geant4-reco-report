"""Reproduce the eight-point calibration and draw its fit residuals."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr
from scipy.stats import chi2


DATA = "#316886"
FIT = "#007c78"
ALT = "#b95331"


def panels(n=1, size=(7.2, 5.0)):
    fig, axes = plt.subplots(2, n, sharex="col", squeeze=False, figsize=size,
                             layout="constrained", height_ratios=(3, 1.35))
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.axhline(0, color=".4", linewidth=.8)
    return fig, axes


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.pdf")
    fig.savefig(folder / f"{name}.png", dpi=155)
    plt.close(fig)


def write_csv(folder, name, columns, rows):
    with (folder / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def plot_cores(output, spectra, core):
    chosen = (1, 10, 300)
    fig, axes = panels(3, (13, 4.7))
    summary = {}
    for i, energy in enumerate(chosen):
        values = spectra[energy]
        mu, sigma, n_core = core(values)
        q16, median, q84 = np.percentile(values, (16, 50, 84))
        w68 = (q84 - q16) / 2
        lo, hi = median - 2.5 * w68, median + 2.5 * w68
        bins = int(np.ceil(np.ptp(values) / (.22 * sigma)))
        edges = np.linspace(values.min(), values.max(), bins + 1)
        observed, _ = np.histogram(values, edges)
        kept = values[np.abs((values - median) / w68) <= 2.5]
        count, _ = np.histogram(kept, edges)
        cdf = ndtr((np.clip(edges, lo, hi) - mu) / sigma)
        expected = np.diff(cdf) * n_core / (cdf[-1] - cdf[0])
        np.testing.assert_equal(count.sum(), n_core)
        np.testing.assert_equal(observed.sum(), len(values))
        np.testing.assert_allclose(expected.sum(), n_core, atol=1e-10)
        active = (edges[1:] > lo) & (edges[:-1] < hi)
        x_core = (np.maximum(edges[:-1], lo) + np.minimum(edges[1:], hi)) / 2
        # Central 68.27% Garwood Poisson intervals for the observed core count.
        obs_lo = np.zeros_like(count, dtype=float)
        obs_lo[count > 0] = chi2.ppf(.158655, 2 * count[count > 0]) / 2
        obs_hi = chi2.ppf(.841345, 2 * (count + 1)) / 2
        err = np.stack((count - obs_lo, obs_hi - count))
        residual = count - expected
        top, low = axes[:, i]
        top.stairs(observed, edges, color=DATA, fill=True, alpha=.25, label="All test photons")
        indices = np.flatnonzero(active)
        core_edges = np.r_[lo, edges[indices[:-1] + 1], hi]
        top.stairs(expected[active], core_edges, color=FIT, linewidth=2, label="Gaussian bin integral")
        top.errorbar(x_core[active], count[active], err[:, active], fmt=".", color=DATA,
                     label="Within fit window")
        low.errorbar(x_core[active], residual[active], err[:, active], fmt=".", color=DATA)
        for ax in (top, low):
            ax.axvline(lo, color=".5", linestyle=":", lw=.8)
            ax.axvline(hi, color=".5", linestyle=":", lw=.8)
        top.set_title(f"{energy} GeV photons, {n_core}/{len(values)} in core")
        low.set_xlabel("Raw 3×3 PS + ECAL [GeV]")
        if i == 0:
            top.set_ylabel("Candidates / bin")
            low.set_ylabel("Obs. − fit")
            top.legend(loc="upper left", fontsize=8)
        summary[energy] = dict(mu_GeV=mu, sigma_GeV=sigma, low_GeV=lo, high_GeV=hi,
                               median_GeV=median, w68_GeV=w68, count=n_core, total=len(values))
        write_csv(output, f"core_{energy}_GeV", (
            "lo_GeV", "hi_GeV", "observed_all", "overlaps_core", "observed_core", "expected_core",
            "observed_minus_fit", "poisson_error_down", "poisson_error_up",
        ), zip(edges[:-1], edges[1:], observed, active, count, expected,
               np.where(active, residual, np.nan), np.where(active, err[0], np.nan),
               np.where(active, err[1], np.nan)))
    save(fig, output, "raw_gaussian_cores")
    return summary


def plot_energy(output, energies, train_peaks, fits, replicas, scale, model, resolution):
    means, widths, counts = train_peaks.T
    train_error = widths / np.sqrt(counts)
    ratio = fits[:, 1] / fits[:, 0]
    ratio_error = (replicas[..., 1] / replicas[..., 0]).std(axis=1, ddof=1)
    peak_error = replicas[..., 0].std(axis=1, ddof=1)
    coeff = resolution(energies, ratio, ratio_error)
    prediction = model(energies, coeff**2)
    axis = np.geomspace(energies.min(), energies.max(), 400)

    fig, (top, low) = panels()
    top, low = top[0], low[0]
    top.errorbar(energies, means, train_error, fmt="o", color=DATA, label="Training peaks")
    top.plot(axis, (axis - scale[1]) / scale[0], color=FIT, label="Weighted linear fit")
    top.set(ylabel="Raw cluster peak [GeV]", yscale="log")
    top.legend()
    low.errorbar(energies, 100 * (np.polyval(scale, means) / energies - 1),
                 100 * scale[0] * train_error / energies, fmt="o", color=DATA, label="Training")
    low.errorbar(energies, 100 * (fits[:, 0] / energies - 1),
                 100 * peak_error / energies, fmt="s", color=ALT, label="Held out")
    low.set(xscale="log", xlabel="Photon beam energy [GeV]", ylabel="Peak bias [%]",
            xticks=energies, xticklabels=energies)
    low.legend(fontsize=8, ncol=2, loc="lower center")
    save(fig, output, "energy_scale")

    fig, (top, low) = panels()
    top, low = top[0], low[0]
    top.errorbar(energies, 100 * ratio, 100 * ratio_error, fmt="o", color=DATA, capsize=2,
                 label="Held-out Gaussian peaks")
    top.plot(axis, 100 * model(axis, coeff**2), color=FIT, label="Resolution fit")
    top.set_ylabel(r"$\sigma/\mu$ [%]")
    top.legend()
    low.errorbar(energies, 100 * (ratio - prediction), 100 * ratio_error,
                 fmt="o", color=DATA, capsize=2)
    low.set(xscale="log", xlabel="Photon beam energy [GeV]", ylabel="Obs. − fit [pp]",
            xticks=energies, xticklabels=energies)
    save(fig, output, "energy_resolution")

    write_csv(output, "energy", (
        "beam_GeV", "train_raw_mu_GeV", "train_raw_sigma_GeV", "train_core_n",
        "train_raw_mu_error_GeV", "train_raw_fit_GeV", "train_calibrated_minus_beam_GeV",
        "test_mu_GeV", "test_sigma_GeV", "test_core_n", "test_mu_bootstrap_error_GeV",
        "test_resolution", "test_resolution_error", "resolution_fit", "resolution_residual",
    ), zip(energies, means, widths, counts.astype(int), train_error,
           (energies - scale[1]) / scale[0], np.polyval(scale, means) - energies,
           fits[:, 0], fits[:, 1], fits[:, 2].astype(int), peak_error, ratio, ratio_error,
           prediction, ratio - prediction))
    return dict(scale=scale, resolution_coefficients=coeff.tolist(),
                resolution_chi2=float(np.sum(((ratio - prediction) / ratio_error)**2)), ndf=5)


def plot_position(output, data, repository, calibration, position_terms):
    with (repository / "talk/position/coefficients.csv").open(newline="") as stream:
        names = ("u_over_pitch", "sin_phi", "sin_2phi", "hinge_155", "hinge_170", "hinge_177")
        coef = {(r["beam"], r["energy_GeV"]): np.nan_to_num([float(r[n]) for n in names])
                for r in csv.DictReader(stream)}
    xy, truth = data["xy_mm"], data["true_xy"]
    good = ((data["particle"] == "gamma") & (data["split"] == "test")
            & (np.abs(truth) <= 202).all(axis=1) & (data["raw_GeV"] > 0))
    rows, stats = [], []
    for beam, short, limit in (("wideCone60mrad", "wide", 185), ("uniform_cone", "narrow", 62)):
        use = good & (data["beam"] == beam)
        fig, axes = panels(2, (10, 5.7))
        energy = data["total_GeV"][use]
        if short == "wide":
            coef[short, "all"] = calibration["position_separate"]
        u = np.linspace(-limit, limit, 1500)
        for dim, (top, low) in enumerate(zip(*axes)):
            measured, target = xy[use, dim], truth[use, dim]
            terms = position_terms(measured)
            pooled = terms @ coef[short, "all"]
            per_energy = np.empty_like(pooled)
            for nominal in np.unique(energy):
                at_energy = energy == nominal
                per_energy[at_energy] = terms[at_energy] @ coef[short, str(nominal)]
            shown = abs(measured) <= limit
            top.scatter(measured[shown], (target - measured)[shown], color=DATA, alpha=.23, s=6,
                        linewidths=0, label="Held-out impacts")
            top.plot(u, position_terms(u) @ coef[short, "all"] - u, color=FIT,
                     lw=1.9, label="Pooled correction")
            pooled_delta, separate_delta = pooled - target, per_energy - target
            low.scatter(measured[shown], pooled_delta[shown], color=DATA, alpha=.22, s=6, linewidths=0,
                        label="Pooled")
            low.scatter(measured[shown], separate_delta[shown], facecolors="none",
                        edgecolors=ALT, alpha=.19,
                        s=10, linewidths=.6, label="Per energy")
            low.set(xlabel=f"Raw {'xy'[dim]} centroid [mm]", xlim=(-limit, limit))
            low.legend(loc="upper left", fontsize=8, ncol=2)
            omitted = int((~shown).sum())
            title = f"{'XY'[dim]} coordinate"
            if omitted:
                title += f" ({omitted} outside horizontal range)"
            top.set_title(title)
            if dim == 0:
                top.set_ylabel("Impact − raw [mm]")
                low.set_ylabel("Reco. − impact [mm]")
                top.legend(fontsize=8)
            rows.extend(zip([short] * len(energy), data["file_name"][use], data["event_id"][use],
                            energy, ["xy"[dim]] * len(energy), measured, target, pooled, per_energy,
                            pooled_delta, separate_delta))
            stats.append(dict(beam=short, axis="xy"[dim], photons=len(energy),
                              outside_display=int((abs(measured) > limit).sum()),
                              rmse_raw=float(np.sqrt(np.mean((measured - target)**2))),
                              rmse_pooled=float(np.sqrt(np.mean(pooled_delta**2))),
                              rmse_per_energy=float(np.sqrt(np.mean(separate_delta**2)))))
        fig.suptitle(f"{'60' if short == 'wide' else '10'} mrad, {use.sum():,} held-out photons")
        save(fig, output, f"position_{short}")
    write_csv(output, "position_residuals", (
        "beam", "file", "event_id", "beam_GeV", "axis", "raw_mm", "impact_mm", "pooled_mm",
        "per_energy_mm", "pooled_residual_mm", "per_energy_residual_mm",
    ), rows)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "code/analysis/reco"))
    from calibration import energy_scale, position_terms
    from energy_fit import core, estimate, model, resolution
    from energy_inputs import ENERGIES

    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    calibration = json.loads((args.results / "calibration.json").read_text())
    with np.load(args.results / "single.npz") as cache:
        data = {key: cache[key] for key in (
            "particle", "beam", "split", "raw_GeV", "total_GeV", "true_xy", "xy_mm",
            "file_name", "event_id",
        )}
    scale = list(energy_scale(data))
    np.testing.assert_allclose(scale, calibration["energy_scale"])
    assert ENERGIES == [1, 2, 5, 10, 50, 100, 200, 300]
    raw = data["raw_GeV"]
    narrow = (data["particle"] == "gamma") & (data["beam"] == "uniform_cone") & (raw > 0)
    train, test = data["split"] == "train", data["split"] == "test"
    groups = [narrow & (data["total_GeV"] == energy) for energy in ENERGIES]
    train_peaks = np.array([core(raw[g & train]) for g in groups])
    spectra = {energy: raw[g & test] for energy, g in zip(ENERGIES, groups)}
    assert [len(values) for values in spectra.values()] == [1000] * 8
    calibrated = [np.polyval(scale, values) for values in spectra.values()]
    rng = np.random.default_rng(42690)
    nominal = [estimate(values, rng, 200) for values in calibrated]
    fits = np.array([entry[:3] for entry in nominal])
    replicas = np.array([entry[3] for entry in nominal])
    with (args.output / "bootstrap_fits.npz").open("wb") as stream:
        np.savez_compressed(stream, beam_GeV=ENERGIES, mu_sigma_GeV=replicas)
    reference = np.loadtxt(args.repo / "talk/fig/energy.csv", skiprows=1, delimiter=",")
    np.testing.assert_allclose(fits[:, 0], reference[:, 4])
    ratios = replicas[..., 1] / replicas[..., 0]
    np.testing.assert_allclose(ratios.std(axis=1, ddof=1), reference[:, 6])
    extra_rng = np.random.default_rng(642690)
    bootstrap = []
    for i, (energy, values) in enumerate(zip(ENERGIES, calibrated)):
        _, _, _, extra = estimate(values, extra_rng, 1000)
        extra_mean, extra_sigma = extra.T
        bootstrap.append(dict(energy_GeV=energy, original_200=float(ratios[i].std(ddof=1)),
                              fixed_mu_200=float(replicas[i, :, 1].std(ddof=1) / fits[i, 0]),
                              independent_1000=float((extra_sigma / extra_mean).std(ddof=1))))
    summary = dict(
        energies_GeV=ENERGIES,
        cores=plot_cores(args.output, spectra, core),
        energy=plot_energy(args.output, np.asarray(ENERGIES), train_peaks, fits, replicas,
                           scale, model, resolution),
        position=plot_position(args.output, data, args.repo, calibration, position_terms),
        bootstrap=bootstrap,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
