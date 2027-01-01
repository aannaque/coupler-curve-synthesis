# Fully Analytical Four-Bar Coupler-Curve Synthesis

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22172112-blue)](https://doi.org/10.5281/zenodo.22172112)

Reference Python implementation for the paper:
**"Algebraic Redundancy, Point-Based Extensions, and Practical Selection for
Fully Analytical Four-Bar Coupler-Curve Synthesis"** (A. Aannaque, 2026),
extending R. Wu, R. Li, S. Bai, *Mech. Mach. Theory* 155 (2021) 104070.

## Overview

This code extends the fully analytical synthesis method of Wu, Li & Bai by
providing:

* An independent symbolic re-derivation of the coupler-curve equation (CCE)
  coefficients using `sympy` (not taken from the original paper's
  intermediate formulas), verified to reproduce their Tables 1-4 and Figs.
  3-5 to within the rounding of the published values (paper, Appendix A).
* A search-free algebraic validity certificate for any 15-coefficient CCE:
  six residuals (k11, k13, k14, k15, k6-k9, k10+k12) that vanish for a genuine
  coupler curve -- the four coefficients the original method leaves unused
  plus two relations hidden among the eleven it uses -- matching the
  codimension-6 redundancy, proved by an exact rank computation.
* A complete fit-seed-polish pipeline (`scipy.optimize.least_squares`,
  trust-region-reflective) to synthesize a linkage directly from discrete
  task points rather than a known exact CCE.
* A Grashof/transmission-angle classifier to choose which cognate and which
  driven pivot to build.
* A study of how often the point-based pipeline recovers the generating linkage
  (Section 5 of the paper): always in the noise-free trials, never in the noisy
  ones, where the starting points obtained from the unconstrained linear fit are
  the weak link.

## Note on version 1.2.1

Versions up to 1.2.0 scored a trial as a success only if it returned the one
original parameter labelling. The six exact solutions (three cognates, each with
the two fixed pivots in either order) trace the same curve and cannot be told
apart by any set of points, so the identifiability results of those versions are
wrong and should not be used. Version 1.2.1 corrects the criterion, replaces the
curve tracer (the old uniform crank-angle sweep left gaps at dead points) and
computes the worst transmission angle exactly.

## Requirements

```
pip install -r requirements.txt
```

Tested with Python 3.13; SymPy's on-import symbolic derivation takes
roughly 10-15 seconds the first time `coupler_curve_synthesis` is imported
in a process.

## Files

| File | Role |
|---|---|
| `coupler_curve_synthesis.py` | Core re-derivation of the CCE, `solve_case`/`solve_from_polynomial` (the exact solver), `validate_coupler_curve` (the six-relation redundancy certificate), and reproduction of Wu et al.'s Tables 1-4 and Figs. 3-5. |
| `precision_point_synthesis.py` | The fit-seed-polish pipeline (`synthesize_from_points`), the point-to-curve distance, and the noise-free/noisy demonstrations (paper Figs. 3 and 4). |
| `mechanism_quality.py` | `classify_linkage` (Grashof condition, worst transmission angle) and `practical_score` (paper Table 4). |
| `identifiability_sweep.py` | The recovery study of Section 5 (paper Table 5): exact-solver seeds against random starts and a near-truth reference, 260 trials. About one to three hours on 4 processes. |
| `identifiability_results.jsonl` | Every polished candidate of every trial; `python identifiability_sweep.py --summary` recomputes the tables from it. |
| `make_paper_figures.py` | Draws the linkage schematic and the workflow diagram (paper Figs. 1 and 2). |
| `main.py` | Convenience wrapper that runs the above in the right order; see Usage. |

There is no separate `validate_coupler_curve.py`, `synthesis_pipeline.py`, or
`generate_figures.py` script -- that functionality lives inside
`coupler_curve_synthesis.py` and `precision_point_synthesis.py` as noted
above, and figures are produced as a side effect of running those files
directly (via `if __name__ == '__main__':`) rather than by a separate
plotting script.

## Usage

Simplest path -- run everything in order:

```
python main.py            # baseline validation + Fig. 3 and Fig. 4 (under a minute)
python main.py --sweep    # also run the recovery study of Table 5 (hours)
```

Or run each piece individually:

1. **Baseline validation and redundancy certificate:**
   `python coupler_curve_synthesis.py` -- reproduces Wu et al.'s Tables 1-4
   and Figs. 3-5, then runs the codimension-6 validity check
   (`validate_coupler_curve`) on both their worked example and an
   independently generated linkage.
2. **Precision-point synthesis (Fig. 3, Fig. 4):**
   `python precision_point_synthesis.py` -- fits a sextic to sampled points
   from a known linkage (noise-free, then noisy), seeds the exact solver,
   polishes geometrically, and re-ranks by practicality.
3. **Recovery study (Table 5):**
   `python identifiability_sweep.py` runs the trials that are not yet in
   `identifiability_results.jsonl`; delete that file to redo them all.
   `--summary` only prints the tables; `--long-polish` repeats part of the
   polishing with ten times the evaluation budget.

To use the solver on your own coupler-curve coefficients or task points,
import `solve_from_polynomial` or `synthesize_from_points` directly; see
their docstrings for the expected input format.

## Citation

If you use this code in your research, please cite the associated paper and,
for the software itself, this repository. The DOI below is the concept DOI
and always resolves to the latest release; cite a specific version's own
DOI instead if you need to pin exactly which release you used.

```
A. Aannaque, aannaque/coupler-curve-synthesis, Zenodo.
https://doi.org/10.5281/zenodo.22172112
```

## License

MIT -- see `LICENSE`.
