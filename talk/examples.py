"""Run from the repository root with the reconstruction environment."""
import sys
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from importlib.util import spec_from_file_location, module_from_spec

import awkward as ak
import numpy as np

root = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(root / 'analysis/reco'))
from tower_inputs import cluster_observables, xy_maps

# Two events, two layers and three cells. Flat order is layer-major.
events = ak.Array(dict(RAW_PS_Energy=[[1, 2, 0], [0, 1, 0]],
                       RAW_ECAL_Energy=[[2, 4, 0, 3, 1, 0], [0, 0, 6, 0, 1, 2]],
                       RAW_SPD_Energy=[[0, 0, 0], [1, 0, 0]]))
plane, _ = xy_maps(events, 2, 3)
print('towers', plane.tolist())
np.testing.assert_array_equal(plane, [[6, 7, 0], [0, 2, 8]])
centers = np.array([[-40.4, 0], [0, 0], [40.4, 0]])
obs = cluster_observables(plane, centers, np.abs(centers) > 0)
print('centroids (mm)', obs['xy_mm'].round(3).tolist())
decay = ak.Array([[22, 22], [], [22, 22]])
print('multiplicities', ak.num(decay).tolist(), 'pairs', ak.to_numpy(decay[ak.num(decay)==2]).shape)

# Use the two historical implementations as-is, without switching branches.
cases = np.zeros((5, 100))
cases[0, [44, 45]] = [10, 10]
cases[1, [44, 45, 46]] = [10, 10, 10]
cases[2, [44, 45, 46]] = [10, 10, 12]
cases[3, [44, 45, 46]] = [24, 9, 12]
cases[4, [22, 34, 23]] = [31, 20, 6]
with TemporaryDirectory() as folder:
    for version in ['7fc42b6', '50abfba', 'v2.2']:
        path = Path(folder) / 'clusters.py'
        path.write_bytes(subprocess.check_output(
            ['git', 'show', version + ':analysis/reco/pi0_clusters.py'], cwd=root))
        spec = spec_from_file_location('clusters', path)
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        seeds, w, shared = mod.find_pairs(cases)
        print(version, seeds.tolist(), 'cluster sums', (cases[:,None] * w).sum(-1).tolist())
np.testing.assert_array_equal(seeds, [[44,-1],[45,-1],[46,-1],[44,46],[22,34]])
np.testing.assert_allclose(w[3,:,45], [2/3, 1/3])
np.testing.assert_allclose(w[4,:,23], [1, 0])
print('weights for cell 45', w[3,:,45], 'cell 23', w[4,:,23])
selected = np.array([True, False, True, True])
common = np.array([True, False, True])
use = selected.copy()
use[selected] = common
print('back to original rows', use.tolist())
# Each row has its own permutation of the two photons.
xy = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
order = np.array([[1, 0], [0, 1]])
print('paired truth', xy[np.arange(2)[:,None], order].tolist())

# A single digitization supports all strict lower-than queries.
thresholds = np.array([3.0, 3.1, 3.2])
s = np.array([2.9, 3.0, 3.1, 3.3])
idx = np.searchsorted(thresholds, s, side="right")
below = np.bincount(idx, minlength=len(thresholds)+1).cumsum()[:-1]
np.testing.assert_array_equal(below, (s[:,None] < thresholds).sum(0))
print('SPD bins', idx.tolist(), 'strictly below', below.tolist())
