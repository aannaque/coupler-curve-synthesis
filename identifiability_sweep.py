"""
Reproduces Table 4 and the text figures of Sections 5.2 and 5.3 of the paper:
how often does the point-based pipeline recover the linkage that generated the
task points, and where does it fail when it does not?

WHAT COUNTS AS RECOVERY. The exact method returns six solutions that share all
fifteen coefficients and therefore trace the same curve: three Roberts-Chebyshev
cognates, each listed twice with the fixed pivots B and C exchanged. No set of
curve points can tell them apart, so a candidate is a success if it matches ANY
of these six (all nine parameters within MATCH_TOL).

FOUR STARTING STRATEGIES, each followed by the identical geometric polish:
  exact  - the (up to) six seeds of the exact solver applied to the
           least-squares sextic; the candidate with the lowest RMS is kept
           ("single": one of these seeds picked at random instead)
  blind  - six seeds drawn uniformly at random; lowest RMS kept
  oracle - one start obtained by perturbing the TRUE parameters by 5 %. This is
           not a usable method: it shows whether the noisy points still contain
           enough information to identify the linkage.
For the primary linkage with noise, two further variants of `exact` are run
(Section 5.3): coordinates centred and rescaled before the linear fit
("normalized"), and the same with Tikhonov regularization ("ridge").

For every failed trial the summary also says whether the best candidate fits the
points WORSE than the oracle solution (a search failure: a better-fitting
linkage exists and was not found) or at least as well (a genuine ambiguity).

Every polished candidate is written to identifiability_results.jsonl, so the
tables can be recomputed without rerunning:  --summary
--long-polish repeats the polish of the exact seeds with ten times the
evaluation budget (noise 0.002, N = 30 and 60) to check that failures are not
caused by stopping too early.

Run time: 13 cells x 20 trials, roughly one to three hours on 4 processes.
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse
import contextlib
import io
import json
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import beta

from coupler_curve_synthesis import K, trace_linkage, solve_case
from precision_point_synthesis import SYM_ORDER, geometric_residual, fit_sextic_from_points

LINKAGES = {
    'crank-rocker': dict(m=0.12, h=0.22, b1=0.05, b2=-0.03, c1=0.31, c2=0.02,
                         l2=0.28, l3=0.33, l4=0.19),
    'double-crank': dict(m=0.12, h=0.10, b1=0.10, b2=0.0, c1=0.13, c2=0.0,
                         l2=0.25, l3=0.30, l4=0.25),
    'double-rocker': dict(m=0.05, h=0.05, b1=0.05, b2=-0.03, c1=0.31, c2=0.02,
                          l2=0.28, l3=0.10, l4=0.19),
}
PRIMARY = 'crank-rocker'
CELLS = ([(PRIMARY, N, s) for N in (15, 30, 60) for s in (0.0, 0.002, 0.005)]
         + [(name, 30, s) for name in ('double-crank', 'double-rocker') for s in (0.0, 0.002)])
MATCH_TOL = 0.02
TRIALS = 20
RESULTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'identifiability_results.jsonl')


def quiet_solve(kstar):
    with contextlib.redirect_stdout(io.StringIO()):
        return [[float(s[k]) for k in SYM_ORDER] for s in solve_case(kstar, 'sweep')]


def exact_equivalents(truth):
    """The six parameter sets that trace exactly the curve of `truth`."""
    symbols = set().union(*(K[i].free_symbols for i in range(16)))
    values = {s: truth[s.name] for s in symbols}
    k0 = float(K[0].subs(values))
    return quiet_solve({i: float(K[i].subs(values)) / k0 for i in range(1, 16)})


def polish(p0, points, max_nfev=300, bound_scale=6.0):
    scale = float(np.ptp(points, axis=0).max()) * bound_scale
    lo = np.array([-scale] * 6 + [1e-4] * 3)
    hi = np.array([scale] * 9)
    sol = least_squares(geometric_residual, np.clip(p0, lo, hi), args=(points,), method='trf',
                        bounds=(lo, hi), max_nfev=max_nfev, diff_step=1e-6)
    return dict(p=[float(v) for v in sol.x], rms=float(np.sqrt(2 * sol.cost / len(points))))


def blind_starts(points, rng, k=6):
    extent = float(np.ptp(points, axis=0).max())
    lo_xy, hi_xy = points.min(axis=0), points.max(axis=0)
    return [[rng.uniform(-extent, extent), rng.uniform(-extent, extent),
             rng.uniform(lo_xy[0], hi_xy[0]), rng.uniform(lo_xy[1], hi_xy[1]),
             rng.uniform(lo_xy[0], hi_xy[0]), rng.uniform(lo_xy[1], hi_xy[1]),
             *rng.uniform(0.05 * extent, 1.5 * extent, 3)] for _ in range(k)]


def normalized_starts(points, ridge=0.0):
    """Exact-solver seeds from a fit made in centred, unit-radius coordinates,
    mapped back to the original ones."""
    centre = points.mean(axis=0)
    radius = float(np.linalg.norm(points - centre, axis=1).max())
    q = (points - centre) / radius
    if ridge == 0.0:
        kfit = fit_sextic_from_points(q)
    else:
        x, y = q[:, 0], q[:, 1]
        r2 = x * x + y * y
        M = np.column_stack([x * r2 ** 2, y * r2 ** 2, x * x * r2, x * y * r2, y * y * r2,
                             x ** 3, x * x * y, x * y * y, y ** 3, x * x, x * y, y * y,
                             x, y, np.ones_like(x)])
        lam = ridge * np.linalg.norm(M, 2) ** 2
        coef = np.linalg.solve(M.T @ M + lam * np.eye(15), -M.T @ r2 ** 3)
        kfit = {i + 1: float(coef[i]) for i in range(15)}
    out = []
    for s in quiet_solve(kfit):
        p = np.array(s) * radius
        p[[2, 4]] += centre[0]
        p[[3, 5]] += centre[1]
        out.append(p.tolist())
    return out


def polish_all(starts, points):
    out = []
    for p0 in starts:
        try:
            out.append(polish(p0, points))
        except (ValueError, np.linalg.LinAlgError):
            continue
    return out


def trial_data(name, N, sigma, trial):
    """The task points of one trial (reproducible), the part of the true curve
    they are drawn from, and the random generators for the other choices."""
    branches = trace_linkage(LINKAGES[name], n=4000)
    arc = branches[0] if name == PRIMARY else max(branches.values(), key=len)
    key = [list(LINKAGES).index(name), N, int(round(sigma * 1e4)), trial]
    rng_data, rng_blind, rng_other = (np.random.default_rng(key + [i]) for i in range(3))
    points = arc[rng_data.choice(len(arc), size=N, replace=False)].copy()
    if sigma > 0:
        points += rng_data.normal(scale=sigma, size=points.shape)
    return points, arc, rng_blind, rng_other


def run_trial(job):
    name, N, sigma, trial = job
    t0 = time.time()
    truth = LINKAGES[name]
    points, _, rng_blind, rng_other = trial_data(name, N, sigma, trial)

    p_true = np.array([truth[k] for k in SYM_ORDER])
    arms = {}

    def attempt(label, make_starts):
        try:
            starts = make_starts()
        except Exception as exc:              # the solver can fail on a wild fit
            arms[label] = []
            arms[label + '_error'] = f'{type(exc).__name__}: {exc}'
            return
        arms[label] = polish_all(starts, points)

    attempt('oracle', lambda: [p_true * (1 + 0.05 * rng_other.standard_normal(9))])
    attempt('exact', lambda: quiet_solve(fit_sextic_from_points(points)))
    attempt('blind', lambda: blind_starts(points, rng_blind))
    if name == PRIMARY and sigma > 0:
        attempt('normalized', lambda: normalized_starts(points))
        attempt('ridge', lambda: normalized_starts(points, ridge=1e-6))
    single = int(rng_other.integers(len(arms['exact']))) if arms['exact'] else None
    return dict(name=name, N=N, sigma=sigma, trial=trial, single=single, arms=arms,
                seconds=round(time.time() - t0, 1))


def is_match(candidate, equivalents):
    return any(np.max(np.abs(np.subtract(candidate['p'], q))) <= MATCH_TOL for q in equivalents)


def clopper_pearson(x, n, conf=0.95):
    alpha = 1 - conf
    lo = 0.0 if x == 0 else beta.ppf(alpha / 2, x, n - x + 1)
    hi = 1.0 if x == n else beta.ppf(1 - alpha / 2, x + 1, n - x)
    return lo, hi


def load():
    if not os.path.exists(RESULTS_FILE):
        return []
    with open(RESULTS_FILE, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize():
    records = load()
    equivalents = {name: exact_equivalents(t) for name, t in LINKAGES.items()}
    labels = ['oracle', 'exact', 'single', 'blind', 'normalized', 'ridge']
    totals = {}
    print('success = matches any of the six equivalent solutions within '
          f'{MATCH_TOL}; brackets: 95% Clopper-Pearson interval')
    for name, N, sigma in CELLS:
        rows = [r for r in records if (r['name'], r['N'], r['sigma']) == (name, N, sigma)]
        if not rows:
            continue
        n = len(rows)
        eq = equivalents[name]
        line = f'{name:>13} N={N:<3} sigma={sigma:.3f} n={n}:'
        search = ambiguous = 0
        best_rms, oracle_rms = [], []
        for label in labels:
            hits, present = 0, False
            for r in rows:
                if label == 'single':
                    cands = [r['arms']['exact'][r['single']]] if r['single'] is not None else []
                elif label in r['arms']:
                    cands = r['arms'][label]
                else:
                    continue
                present = True
                best = min(cands, key=lambda c: c['rms']) if cands else None
                ok = best is not None and is_match(best, eq)
                hits += ok
                if label == 'exact' and best is not None:
                    best_rms.append(best['rms'])
                    oracle = r['arms']['oracle'][0]['rms']
                    oracle_rms.append(oracle)
                    if not ok:
                        if best['rms'] > 1.05 * oracle + 1e-5:
                            search += 1
                        else:
                            ambiguous += 1
            if present:
                lo, hi = clopper_pearson(hits, n)
                line += f'  {label} {hits / n:.2f} [{lo:.2f},{hi:.2f}]'
                t = totals.setdefault(label, [0, 0])
                t[0] += hits
                t[1] += n
        print(line)
        if best_rms:
            print(f'{"":>13} exact: median RMS {np.median(best_rms):.1e} (oracle '
                  f'{np.median(oracle_rms):.1e}); failures: {search} search, {ambiguous} ambiguity')
    print('pooled:', '  '.join(f'{k} {v[0]}/{v[1]}' for k, v in totals.items()))
    for label, rows in (('noise-free', [r for r in records if r['sigma'] == 0]),
                        ('noisy', [r for r in records if r['sigma'] > 0])):
        for arm in ('oracle', 'exact', 'blind'):
            best = [(min(r['arms'][arm], key=lambda c: c['rms']), r['name']) for r in rows if r['arms'][arm]]
            err = np.array([min(np.max(np.abs(np.subtract(b['p'], q))) for q in equivalents[nm])
                            for b, nm in best])
            print(f'{label:>10} {arm:>6} (all {len(rows)} trials): success at tolerance 0.02/0.05/0.1 = '
                  + '/'.join(f'{np.sum(err <= t) / len(rows):.2f}' for t in (0.02, 0.05, 0.1))
                  + f'; median RMS {np.median([b["rms"] for b, _ in best]):.1e}')
    noisy_exact = [r for r in records if r['sigma'] > 0]
    print('noisy trials without any exact seed:',
          sum(not r['arms']['exact'] for r in noisy_exact), 'of', len(noisy_exact),
          '; seed counts seen:', sorted({len(r['arms']['exact']) for r in noisy_exact}))
    print('curve error: RMS distance from the sampled true arc to the recovered curve (median)')
    for name, N, sigma in CELLS:
        if sigma == 0:
            continue
        rows = [r for r in records if (r['name'], r['N'], r['sigma']) == (name, N, sigma)]
        line = f'{name:>13} N={N:<3} sigma={sigma:.3f}:'
        for arm in ('oracle', 'exact', 'blind'):
            dist = []
            for r in rows:
                if r['arms'][arm]:
                    arc = trial_data(name, N, sigma, r['trial'])[1]
                    best = min(r['arms'][arm], key=lambda c: c['rms'])
                    dist.append(np.sqrt(np.mean(geometric_residual(best['p'], arc[::8]) ** 2)))
            line += f'  {arm} {np.median(dist):.1e} ({len(dist)})' if dist else f'  {arm} --'
        print(line)
    errors = [v for r in records for k, v in r['arms'].items() if k.endswith('_error')]
    print(f'solver errors: {len(errors)}', sorted(set(errors))[:5])


def repolish(record):
    points = trial_data(record['name'], record['N'], record['sigma'], record['trial'])[0]
    return record, [polish(c['p'], points, max_nfev=3000) for c in record['arms']['exact']]


def long_polish(workers):
    equivalents = exact_equivalents(LINKAGES[PRIMARY])
    rows = [r for r in load() if r['name'] == PRIMARY and r['sigma'] == 0.002 and r['N'] in (30, 60)]
    with Pool(workers) as pool:
        results = list(pool.imap_unordered(repolish, rows))
    for N in (30, 60):
        hits = worse = total = 0
        for record, cands in results:
            if record['N'] != N:
                continue
            total += 1
            if cands:
                best = min(cands, key=lambda c: c['rms'])
                hits += is_match(best, equivalents)
                worse += best['rms'] > 1.05 * record['arms']['oracle'][0]['rms'] + 1e-5
        print(f'3000 evaluations, N={N} sigma=0.002: {hits}/{total} successes, '
              f'{worse} still fit worse than the oracle solution')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--trials', type=int, default=TRIALS)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--summary', action='store_true', help='only summarize the saved results')
    parser.add_argument('--long-polish', action='store_true',
                        help='re-polish some noisy trials with ten times the evaluations')
    args = parser.parse_args()
    if args.long_polish:
        long_polish(args.workers)
        return

    if not args.summary:
        done = {(r['name'], r['N'], r['sigma'], r['trial']) for r in load()}
        jobs = [(name, N, sigma, t) for t in range(args.trials) for name, N, sigma in CELLS
                if (name, N, sigma, t) not in done]
        print(f'{len(jobs)} trials to run ({len(done)} already saved) on {args.workers} processes',
              flush=True)
        t0 = time.time()
        with Pool(args.workers) as pool, open(RESULTS_FILE, 'a', encoding='utf-8') as f:
            for i, rec in enumerate(pool.imap_unordered(run_trial, jobs), 1):
                f.write(json.dumps(rec) + '\n')
                f.flush()
                if i % 13 == 0 or i == len(jobs):
                    print(f'  {i}/{len(jobs)} trials, {time.time() - t0:.0f}s', flush=True)
    summarize()


if __name__ == '__main__':
    main()
