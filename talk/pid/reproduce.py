"""Reproduce v2.2 50 GeV PID and draw the test-sample figures."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from uproot.source.file import MemmapSource
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "code"
sys.path.insert(0, str(REPO / "analysis" / "reco"))
import pid

LABELS = (r"$\gamma$", r"$e^-$", r"$\pi^+$")
COLORS = ("#1262a0", "#aa3500", "#148064")
STYLES = ("-", "--", "-.")
MODES = (("spd_ratio", False, True), ("spd_ratio_ecal", True, True), ("spd_ecal", True, False))


def binary_spd(samples):
    gamma, electron = samples["train"][:2]
    # Compare macro efficiencies over a common denominator so ties are exact.
    scores = ((gamma[:, 0, None] < pid.S_GRID).sum(axis=0) * len(electron)
              + (electron[:, 0, None] >= pid.S_GRID).sum(axis=0) * len(gamma))
    optima = pid.S_GRID[scores == scores.max()]

    def evaluate(threshold):
        counts, rates = {}, {}
        for split, groups in samples.items():
            matrix = np.array([np.bincount((s[:, 0] >= threshold).astype(int), minlength=2)
                               for s in groups[:2]])
            counts[split] = matrix.tolist()
            n0, n1 = matrix.sum(axis=1)
            rates[split] = (matrix[0, 0] * n1 + matrix[1, 1] * n0) / (2 * n0 * n1)
        return dict(spd_threshold_MeV=threshold, train_macro_efficiency=rates["train"],
                    counts=counts["test"], train_counts=counts["train"],
                    macro_efficiency=rates["test"])

    return dict(**evaluate(optima[0]), other_train_optima=[evaluate(t) for t in optima[1:]])


def axes():
    fig, ax = plt.subplots(figsize=(6, 4), layout=None)
    fig.subplots_adjust(left=.145, right=.98, bottom=.20, top=.86)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dedede", linewidth=.65)
    ax.set_axisbelow(True)
    return fig, ax


def header(ax):
    ax.legend(loc="lower left", bbox_to_anchor=(-.01, 1.035, 1, .16),
              ncol=3, borderaxespad=0, frameon=False, columnspacing=1.1)


def histogram(values, edges, xlabel, out, cuts=(), invalid=None):
    fig, ax = axes()
    footer = []
    for label, color, style, x in zip(LABELS, COLORS, STYLES, values):
        valid = np.isfinite(x)
        counts, _ = np.histogram(x[valid], bins=edges)
        ax.stairs(counts / len(x) * 100, edges, color=color, linestyle=style,
                  linewidth=2.1, label=label)
        footer.append(f"{label} {np.count_nonzero(valid & (x > edges[-1]))}")
    for cut in cuts:
        ax.axvline(cut, color="#3e3e3e", linewidth=1.6, linestyle=":")
        ax.text(cut + .015 * edges[-1], .93, f"{cut:g}", transform=ax.get_xaxis_transform(),
                va="top", fontsize=14)
    ax.set(xlabel=xlabel, ylabel="Events / bin [%]", xlim=(edges[0], edges[-1]), ylim=(0, None))
    header(ax)
    note = f"Above range: {', '.join(footer)}"
    if invalid is not None and sum(invalid):
        note += f"   |   Zero ECAL: {sum(invalid)}"
    fig.text(.145, .016, note, fontsize=12)
    fig.savefig(out)
    plt.close(fig)


def joint(test, config, out):
    fig, ax = axes()
    xcut, ycut = config["spd_threshold_MeV"], config["ecal_threshold_GeV"]
    xrange, yrange = (0, 22), (0, 10.15)
    markers = ("o", "^", "s")
    for index in (2, 0, 1):
        spd, _, ecal = test[index].T
        ax.scatter(spd, ecal, s=10, marker=markers[index], color=COLORS[index],
                   label=LABELS[index], alpha=.54, linewidths=0, zorder=2)
    handles, labels = ax.get_legend_handles_labels()
    order = (1, 2, 0)
    legend = ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower left", bbox_to_anchor=(-.01, 1.035, 1, .16),
              ncol=3, borderaxespad=0, frameon=False, columnspacing=1.5,
              markerscale=2)
    for handle in legend.legend_handles:
        handle.set_alpha(1.)
    ax.text(xcut + .35, 9.5, f"{xcut:g}", va="center", fontsize=13)
    ax.text(19, ycut - .2, f"{ycut:.1f}", va="top", fontsize=13)
    ax.axhline(ycut, color="#303030", linewidth=1.3, linestyle="--", zorder=3)
    ax.vlines(xcut, ycut, yrange[1], color="#303030", linewidth=1.3, linestyles="--", zorder=3)
    ax.annotate(r"$\gamma$", (1.5, 9.5), ha="center", va="center", color=COLORS[0], fontsize=17)
    ax.annotate(r"$e^-$", (12.5, 9.5), ha="center", va="center", color=COLORS[1], fontsize=17)
    ax.annotate(r"$\pi^+$", (18.5, 6.0), ha="center", va="center", color=COLORS[2], fontsize=17)
    ax.set(xlabel="SPD deposit [MeV]", ylabel="ECAL deposit [GeV]",
           xlim=(-.35, xrange[1]), ylim=(-.15, yrange[1]))
    over = [(s[:, 0] > xrange[1]) | (s[:, 2] > yrange[1]) for s in test]
    footer = ", ".join(f"{label} {mask.sum()}" for label, mask in zip(LABELS, over))
    fig.text(.145, .016, f"Outside axes: {footer}", fontsize=12)
    fig.savefig(out)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REPO / pid.MANIFEST_PATHS[-1])
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    original_open = pid.uproot.open
    with patch.object(pid.uproot, "open", side_effect=lambda path: original_open(
            path, handler=MemmapSource, use_threads=False)):
        samples = pid.read_samples(args.manifest)
    test = samples["test"]
    zero_ecal = {split: [int((s[:, 2] == 0).sum()) for s in groups]
                 for split, groups in samples.items()}
    result = dict(labels=pid.SPECIES, zero_ecal=zero_ecal)
    reproduction = {}
    for name, use_ecal, use_ratio in MODES:
        settings = pid.optimize(samples["train"], use_ecal, use_ratio)
        train = pid.evaluate(samples["train"], settings)
        np.testing.assert_allclose(train["macro_efficiency"], settings[0])
        result[name] = pid.evaluate(test, settings)
        reproduction[name] = train["counts"]

    full = result["spd_ratio_ecal"]
    upper = np.inf if full["ratio_high"] is None else full["ratio_high"]
    result["rejected_by_ratio_after_ecal"] = {
        split: [int(np.sum((c >= full["ecal_threshold_GeV"])
                           & ((r < full["ratio_low"]) | (r >= upper))))
                for _, r, c in (s.T for s in groups)]
        for split, groups in samples.items()
    }
    binary = binary_spd(samples)
    result.update(spd_only_binary=binary, train_counts=reproduction,
                  test_medians=dict(zip(pid.SPECIES, [np.median(s, axis=0).tolist() for s in test])),
                  test_zero_spd=[int((s[:, 0] == 0).sum()) for s in test],
                  test_zero_ratio=[int((s[:, 1] == 0).sum()) for s in test])
    (args.output_dir / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "legend.fontsize": 15,
                         "pdf.fonttype": 42, "mathtext.default": "regular"})
    histogram([s[:, 0] for s in test], np.linspace(0, 12, 31), "SPD deposit [MeV]",
              args.output_dir / "spd.pdf", (binary["spd_threshold_MeV"],))
    histogram([s[:, 2] for s in test], np.linspace(0, 10, 51), "ECAL deposit [GeV]",
              args.output_dir / "ecal.pdf", (result["spd_ecal"]["ecal_threshold_GeV"],))
    joint(test, result["spd_ecal"], args.output_dir / "joint.pdf")
    ratio = result["spd_ratio"]
    histogram([100 * s[:, 1] for s in test], np.linspace(0, 8, 33), "PS / ECAL deposit [%]",
              args.output_dir / "ps.pdf", (100 * ratio["ratio_low"], 100 * ratio["ratio_high"]),
              invalid=zero_ecal["test"])


if __name__ == "__main__":
    main()
