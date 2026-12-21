# From the repository root, run source talk/env.sh && make -C talk
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/calo-mpl-$UID}"

if ! command -v xelatex >/dev/null; then
    export PATH="/cvmfs/sft.cern.ch/lcg/external/texlive/2025/bin/x86_64-linux:$PATH"
fi

# Select an interpreter for optional analysis targets without activating a venv.
for TALK_PYTHON in "${TALK_PYTHON:-python3}" python3 python; do
    if "$TALK_PYTHON" -B -c 'import awkward, matplotlib, numpy, scipy, uproot' 2>/dev/null; then
        export TALK_PYTHON
        break
    fi
done
