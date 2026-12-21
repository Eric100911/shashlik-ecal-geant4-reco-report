# Report progress

| Dataset | Results | Code provenance |
| --- | --- | --- |
| `20261214-v01` | [Energy, particle ID, position and π⁰ reconstruction](docs/reco/README.md). [Calibration method review](docs/calibration-review-v01.md). | The v01 handoff records simulation revision `49e39ec` and the historical analysis workflow. |
| `20261215-v02_G4_POLYSTYRENE` | [Photon calibration and π⁰ validation](docs/reco/v02.md). The archived results were reproduced from 36,000 events across 270 ROOT shards. | Results archived at `0348ff8` and checked against the workflow released as `v2.2` at `1d4f808`. |
| `20261216-v02_G4_POLYSTYRENE_uniformFace` | [Production and validation](docs/reco/uniform-face.md) cover 150,000 photons at 1, 2 and 5 GeV. This entry records the sample before downstream reconstruction. | Production implementation released as `v2.1` at `3284e8a`. |
| `20261221-v02-pid` | [Bilingual presentation](talk/README.md) and [five-energy PID comparison](talk/pid/windows-means.csv). The 30,000 new events are for PID only. Calibration and diphoton validation use the original v02 sample. | Simulation reproduced from `v2.2` at `1d4f808` with the original build flags. Window analysis and figures use [v2.3](code/analysis/reco/PID.md). |
