# Shashlik ECAL reports

- [Geant4 simulation and event reconstruction](talk/README.md) includes the [Chinese slides](talk/main.pdf), [English slides](talk/english.pdf), Beamer sources and validation tables.
- [v02 reconstruction and validation](docs/reco/v02.md) covers photon energy, front-face position and π⁰ mass, with plots and archived result tables.
- [v02 uniform-face production](docs/reco/uniform-face.md) records the independent sample for follow-up position calibration.
- [v01 analysis handoff](docs/reco/README.md) links the report chapters, [offline report](docs/reco/report.html) and collaborator comparison. The [calibration review](docs/calibration-review-v01.md) records the method comparisons.
- [Progress log](PROGRESS.md) records the datasets, results and corresponding code revisions.

## Code and reproduction

The `code/` submodule contains the Geant4 simulation, production tools and reconstruction code. Run `git submodule update --init` from a report checkout to retrieve the pinned revision. The v02 report gives the input dataset and reproduction commands.

When publishing new results, record the dataset identifier and evaluation split in the report. Commit the figures and summary tables together with the submodule revision that produced them. Keep ROOT samples and intermediate caches in data storage.

To rebuild the v01 offline HTML from the archived chapters and PNGs, run `python tools/build_report.py` with Python-Markdown installed.
