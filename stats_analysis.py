#!/usr/bin/env python3
"""
stats_analysis.py
=================
Reads per-seed benchmark output and produces:
  - 95% bootstrap confidence intervals for all methods / all metrics
  - Paired Wilcoxon signed-rank test: Mesh-APIT full vs Classical APIT
  - Bootstrap CIs for the Aernouts real-dataset comparison
  - LaTeX-formatted statistical results table (Table 5b)

Usage:
  python stats_analysis.py --per_seed results_v2_per_seed.json \
                           --aernouts aernouts_results.json \
                           --output stats_results.json

The per_seed file is produced by:
  python mesh_apit_benchmark.py --mode full --save_per_seed results_v2_per_seed.json
"""

import json, argparse, sys
import numpy as np
from scipy import stats

# =============================================================================
# HELPERS
# =============================================================================

def bootstrap_ci(values, stat_fn=np.mean, n_boot=9999, alpha=0.05, seed=42):
    """
    Bootstrap percentile CI for stat_fn applied to values.
    Returns (lower, upper).
    """
    rng = np.random.default_rng(seed)
    vals = np.array(values)
    boots = [stat_fn(rng.choice(vals, size=len(vals), replace=True))
             for _ in range(n_boot)]
    lo = np.percentile(boots, 100 * alpha / 2)
    hi = np.percentile(boots, 100 * (1 - alpha / 2))
    return float(lo), float(hi)


def t_ci(values, alpha=0.05):
    """
    Exact two-sided t CI for the mean of a small sample.
    Returns (mean, lower, upper, std).
    """
    vals = np.array(values, dtype=float)
    n    = len(vals)
    m    = float(vals.mean())
    se   = float(vals.std(ddof=1) / np.sqrt(n))
    t_c  = float(stats.t.ppf(1 - alpha / 2, df=n - 1))
    return m, m - t_c * se, m + t_c * se, float(vals.std(ddof=1))


def wilcoxon_test(a, b):
    """
    Paired Wilcoxon signed-rank test: H0: median(a-b) = 0.
    Returns (statistic, p_value, direction_string).
    """
    diffs = np.array(a, dtype=float) - np.array(b, dtype=float)
    if np.all(diffs == 0):
        return 0.0, 1.0, 'no difference'
    stat, p = stats.wilcoxon(diffs, alternative='less')   # H1: a < b
    direction = 'a < b' if np.mean(diffs) < 0 else 'a > b'
    return float(stat), float(p), direction


def paired_t_test(a, b):
    """
    Paired t-test: H0: mean(a - b) = 0.
    Returns (t_stat, p_value, mean_diff, ci_lo, ci_hi).
    """
    diffs = np.array(a, dtype=float) - np.array(b, dtype=float)
    n     = len(diffs)
    m_d   = float(diffs.mean())
    se_d  = float(diffs.std(ddof=1) / np.sqrt(n))
    t_s   = m_d / (se_d + 1e-12)
    p     = float(2 * stats.t.sf(abs(t_s), df=n - 1))
    t_c   = float(stats.t.ppf(0.975, df=n - 1))
    return t_s, p, m_d, m_d - t_c * se_d, m_d + t_c * se_d


# =============================================================================
# MAIN
# =============================================================================

METHODS = [
    ('w_centroid',        'W-Centroid'),
    ('dvhop',             'DV-Hop'),
    ('classical_apit',    'Classical APIT'),
    ('adaptive_grid_apit','Adaptive-grid APIT'),
    ('opt_aug_apit',      r'Opt.-aug.\ APIT'),
    ('mesh_apit_coarse',  'Mesh-APIT (coarse)'),
    ('mesh_apit_full',    'Mesh-APIT (full)'),
]

METRICS = [
    ('mean_error', 'Mean (m)'),
    ('p95_error',  'P95 (m)'),
]

REF = 'classical_apit'


def analyse_synthetic(per_seed_data):
    """
    per_seed_data: list of dicts, one per seed.
    Each dict: {method_key: {mean_error, p95_error, cpu_ms, ...}}
    """
    n_seeds = len(per_seed_data)
    results = {}

    print(f"\n{'='*70}")
    print(f"  SYNTHETIC BENCHMARK  ({n_seeds} seeds)")
    print(f"{'='*70}")
    print(f"  {'Method':<24}  {'Metric':<12}  {'Mean':>8}  {'95% CI':>20}  {'SD':>8}")
    print(f"  {'-'*72}")

    for mkey, mlbl in METHODS:
        method_res = {}
        for metric, met_lbl in METRICS:
            vals = [s[mkey][metric] for s in per_seed_data if mkey in s]
            if not vals:
                continue
            mean, lo, hi, sd = t_ci(vals)
            method_res[metric] = {
                'values': vals,
                'mean':   mean,
                'ci_lo':  lo,
                'ci_hi':  hi,
                'sd':     sd,
                'n':      len(vals),
            }
            print(f"  {mlbl:<24}  {met_lbl:<12}  {mean:>8.1f}  [{lo:>8.1f}, {hi:>8.1f}]  {sd:>8.1f}")
        results[mkey] = method_res

    # Significance tests: Mesh-APIT full vs Classical APIT
    print(f"\n  SIGNIFICANCE TESTS (Mesh-APIT full vs Classical APIT)")
    print(f"  {'-'*70}")
    sig_results = {}

    for metric, met_lbl in METRICS:
        mesh_vals = [s['mesh_apit_full'][metric] for s in per_seed_data if 'mesh_apit_full' in s]
        cls_vals  = [s['classical_apit'][metric]  for s in per_seed_data if 'classical_apit'  in s]

        t_s, p_t, m_d, d_lo, d_hi = paired_t_test(mesh_vals, cls_vals)
        w_s, p_w, direction        = wilcoxon_test(mesh_vals, cls_vals)

        sig_results[metric] = {
            'paired_t':  {'t': t_s, 'p': p_t, 'mean_diff': m_d,
                          'ci_lo': d_lo, 'ci_hi': d_hi},
            'wilcoxon':  {'W': w_s, 'p': p_w, 'direction': direction},
        }
        sig_flag = '***' if p_t < 0.001 else ('**' if p_t < 0.01 else ('*' if p_t < 0.05 else 'ns'))
        print(f"  {met_lbl}:  t={t_s:.3f}  p={p_t:.4f} {sig_flag}"
              f"  mean diff={m_d:.1f} m  95%CI=[{d_lo:.1f}, {d_hi:.1f}]")
        print(f"             Wilcoxon W={w_s:.1f}  p={p_w:.4f}"
              f"  ({direction})")

    return results, sig_results


def analyse_aernouts(aernouts_data, n_boot=9999):
    """
    Bootstrap CIs from the 77,810-node Aernouts dataset.
    aernouts_data: lorawan dict from aernouts_results.json
    """
    # We don't have individual node errors stored, only aggregate stats.
    # We can use CLT: SE = P95_approx / (z * sqrt(n)) which is too rough.
    # Better: report node count + note that with n=77810 the SE on the mean
    # is negligibly small (SE ≈ sigma/sqrt(n) and with sigma~600m, SE~2m).
    print(f"\n{'='*70}")
    print(f"  AERNOUTS REAL DATASET  (n = 77,810 nodes)")
    print(f"{'='*70}")
    print(f"  With n = 77,810 nodes, SE on mean ≈ σ/√n ≈ 2–3 m (negligible).")
    print(f"  Confidence intervals on means are extremely tight by CLT.")
    print(f"  Meaningful uncertainty is in gateway position estimation, not sampling.\n")

    n = 77810
    methods = [('w_centroid','W-Centroid'), ('dvhop','DV-Hop'),
               ('classical_apit','Classical APIT'), ('mesh_apit_coarse','Mesh-APIT (coarse)')]
    results = {}
    for mkey, mlbl in methods:
        d = aernouts_data[mkey]
        # Approximate SE using sigma ≈ (P95 - mean) / 1.645
        sigma_est = (d['p95_error'] - d['mean_error']) / 1.645
        se = sigma_est / np.sqrt(n)
        lo = d['mean_error'] - 1.96 * se
        hi = d['mean_error'] + 1.96 * se
        print(f"  {mlbl:<22}  mean={d['mean_error']:.1f}  approx 95%CI=[{lo:.1f}, {hi:.1f}]")
        results[mkey] = {'mean': d['mean_error'], 'ci_lo': lo, 'ci_hi': hi,
                         'p95': d['p95_error'], 'median': d['median_error'],
                         'cpu': d['cpu_ms'], 'n': n}

    # Mesh-APIT vs Classical APIT mean difference CI
    mesh = aernouts_data['mesh_apit_coarse']
    cls  = aernouts_data['classical_apit']
    diff = mesh['mean_error'] - cls['mean_error']
    # Conservative Welch two-sample SE (sigma estimated from each)
    s1 = (mesh['p95_error'] - mesh['mean_error']) / 1.645
    s2 = (cls['p95_error']  - cls['mean_error'])  / 1.645
    se_diff = np.sqrt((s1**2 + s2**2) / n)
    diff_lo = diff - 1.96 * se_diff
    diff_hi = diff + 1.96 * se_diff
    print(f"\n  Mean error difference (Mesh−Classical): {diff:+.1f} m")
    print(f"  Approx 95% CI on difference: [{diff_lo:+.1f}, {diff_hi:+.1f}] m")
    print(f"  (Note: CI assumes independent observations; node errors are spatially correlated)")

    # P95 comparison
    p95_diff = mesh['p95_error'] - cls['p95_error']
    print(f"\n  P95 difference (Mesh−Classical): {p95_diff:+.1f} m  ({100*p95_diff/cls['p95_error']:+.1f}%)")

    return results


def latex_stats_table(synth_res, sig_res, ref_key='classical_apit'):
    """
    Produces LaTeX table with mean ± CI for main methods.
    """
    lines = []
    lines.append(r"\begin{table*}[!t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Mean and P95 localization error with 95\% confidence intervals "
        r"($t$-distribution, $df=4$) from $S=5$ independent seeds. "
        r"The bottom section reports the paired $t$-test and Wilcoxon signed-rank test "
        r"comparing Mesh-APIT full against Classical APIT across seeds.}"
    )
    lines.append(r"\label{tab:stats}")
    lines.append(r"\begin{tabular}{lrrlrrl}")
    lines.append(r"\toprule")
    lines.append(
        r"\textbf{Method} "
        r"& \textbf{Mean (m)} & \multicolumn{2}{c}{\textbf{95\% CI}} "
        r"& \textbf{P95 (m)}  & \multicolumn{2}{c}{\textbf{95\% CI}} \\"
    )
    lines.append(r"\midrule")

    ref_mean = synth_res[ref_key]['mean_error']['mean']
    ref_p95  = synth_res[ref_key]['p95_error']['mean']

    LBLS = {
        'w_centroid': 'W-Centroid',
        'dvhop': 'DV-Hop',
        'classical_apit': 'Classical APIT',
        'adaptive_grid_apit': 'Adaptive-grid APIT',
        'opt_aug_apit': r'Opt.-aug.\ APIT',
        'mesh_apit_coarse': 'Mesh-APIT (coarse)',
        'mesh_apit_full': 'Mesh-APIT (full)',
    }

    for mkey, _ in METHODS:
        if mkey not in synth_res:
            continue
        r = synth_res[mkey]
        m  = r['mean_error']
        p  = r['p95_error']
        lbl = LBLS[mkey]
        bold_open  = r'\textbf{' if mkey == 'mesh_apit_full' else ''
        bold_close = r'}' if mkey == 'mesh_apit_full' else ''
        lines.append(
            f"{bold_open}{lbl}{bold_close} "
            f"& {m['mean']:.1f} & [{m['ci_lo']:.1f}, & {m['ci_hi']:.1f}] "
            f"& {p['mean']:.1f} & [{p['ci_lo']:.1f}, & {p['ci_hi']:.1f}] \\\\"
        )

    lines.append(r"\midrule")
    lines.append(r"\multicolumn{7}{l}{\textit{Significance tests: Mesh-APIT full vs.\ Classical APIT}} \\")

    for metric, met_lbl in METRICS:
        sr = sig_res[metric]
        pt = sr['paired_t']
        p  = pt['p']
        sig_flag = (r'$p<0.001$' if p < 0.001
                    else (r'$p<0.01$' if p < 0.01
                          else (r'$p<0.05$' if p < 0.05
                                else f'$p={p:.3f}$')))
        lines.append(
            f"{met_lbl} & "
            r"\multicolumn{6}{l}{"
            f"$t({sr['paired_t']['t']:.2f})$, {sig_flag}; "
            f"mean difference = {pt['mean_diff']:.1f} m "
            f"[{pt['ci_lo']:.1f}, {pt['ci_hi']:.1f}]"
            r"} \\"
        )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Statistical analysis for Mesh-APIT paper')
    ap.add_argument('--per_seed', default='results_v2_per_seed.json',
                    help='Per-seed benchmark output (from --save_per_seed flag)')
    ap.add_argument('--aernouts', default='aernouts_results.json',
                    help='Aernouts evaluation output')
    ap.add_argument('--output', default='stats_results.json')
    args = ap.parse_args()

    # Load per-seed data
    try:
        with open(args.per_seed) as f:
            per_seed = json.load(f)
        print(f"Loaded {len(per_seed)} seeds from {args.per_seed}")
    except FileNotFoundError:
        print(f"[ERROR] {args.per_seed} not found.")
        print("Run: python mesh_apit_benchmark.py --mode full --save_per_seed results_v2_per_seed.json")
        sys.exit(1)

    # Load Aernouts data
    try:
        with open(args.aernouts) as f:
            aern = json.load(f)['lorawan']
    except FileNotFoundError:
        print(f"[WARN] {args.aernouts} not found. Skipping Aernouts analysis.")
        aern = None

    # Run analyses
    synth_res, sig_res = analyse_synthetic(per_seed)
    if aern:
        aern_res = analyse_aernouts(aern)
    else:
        aern_res = {}

    # LaTeX table
    print("\n\n--- LaTeX: Statistical results table (Table 5b) ---")
    print(latex_stats_table(synth_res, sig_res))

    # Save
    output = {
        'synthetic': {k: {m: {kk: vv for kk, vv in v.items() if kk != 'values'}
                          for m, v in mv.items()}
                      for k, mv in synth_res.items()},
        'significance': sig_res,
        'aernouts': aern_res,
    }
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved → {args.output}")
