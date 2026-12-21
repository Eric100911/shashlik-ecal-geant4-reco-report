.PHONY: all main.pdf english.pdf examples figures
all: main.pdf english.pdf

TALK_PYTHON ?= python3
export OPENBLAS_NUM_THREADS = 1

main.pdf english.pdf: %.pdf: %.tex
	@set -e; build=$$(mktemp -d "$${TMPDIR:-/tmp}/calo-$*.XXXXXX"); \
	echo "Building $@ in $$build"; \
	for pass in 1 2; do \
	    xelatex -halt-on-error -file-line-error -interaction=nonstopmode \
	        -output-directory="$$build" "$<"; \
	done; \
	cp "$$build/$@" "$@"

examples:
	cd .. && "$(TALK_PYTHON)" -B talk/examples.py

figures:
	@test -n "$(RESULTS)" || { echo "Usage: make -C talk figures RESULTS=/path/to/results" >&2; exit 2; }
	"$(TALK_PYTHON)" -B figures.py "$(RESULTS)"
	"$(TALK_PYTHON)" -B position/refit.py "$(RESULTS)"
	"$(TALK_PYTHON)" -B selection/scan.py "$(RESULTS)"

.PHONY: checks
checks:
	@test -n "$(RESULTS)" || { echo "Usage: make -C talk checks RESULTS=/path/to/results" >&2; exit 2; }
	@set -e; scratch=$$(mktemp -d); \
	echo "Analysis output: $$scratch"; \
	"$(TALK_PYTHON)" -B review/fit_figures.py --repo .. --results "$(abspath $(RESULTS))" --output "$$scratch/fits"; \
	(cd .. && "$(TALK_PYTHON)" -B talk/review/overlap.py "$(abspath $(RESULTS))" "$$scratch/overlap"); \
	(cd .. && MPLBACKEND=Agg "$(TALK_PYTHON)" -B talk/review/check.py "$(abspath $(RESULTS))" "$$scratch" >"$$scratch/results.txt"); \
	cp "$$scratch/results.txt" review/results.txt; \
	for f in raw_gaussian_cores energy_resolution energy_scale position_wide; do cp "$$scratch/fits/$$f.pdf" fig/; done; \
	cp "$$scratch/overlap/overlay.pdf" "$$scratch/overlap/pi0.pdf" fig/
