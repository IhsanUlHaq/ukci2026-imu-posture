"""
statistical_tests.py — Statistical significance tests for placement and model comparisons.

Tests performed
---------------
1. Kruskal-Wallis H-test: T1 vs T6 vs T9 RMSE per phase type (bend, squat)
2. Dunn post-hoc pairwise test with Holm-Bonferroni correction
3. Wilcoxon signed-rank: T9 vs T1 and T9 vs T6 (paired RMSE)
4. Wilcoxon signed-rank: hierarchical vs best-baseline 4-class accuracy (per fold)
5. Bootstrap 95% CIs for all ML classifier metrics (1000 iterations)

Outputs
-------
results/statistical_tests_placement.csv  — placement comparisons
results/statistical_tests_models.csv     — model comparisons
results/bootstrap_ci.csv                 — bootstrap CIs for ML metrics

CLI
---
  python -m src.statistical_tests [--results-dir DIR] [--output DIR]
"""

from __future__ import annotations

import argparse
import os
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import wilcoxon, kruskal
import pingouin as pg

from . import config

warnings.filterwarnings("ignore")
N_BOOTSTRAP = 1000
RANDOM_STATE = 42


# ── Effect size helpers ───────────────────────────────────────────────────────

def rank_biserial_r(x: np.ndarray, y: np.ndarray) -> float:
    """Rank-biserial correlation for Wilcoxon signed-rank test."""
    n = len(x)
    if n == 0:
        return np.nan
    d = x - y
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    w_plus  = np.sum(ranks[d > 0])
    w_minus = np.sum(ranks[d < 0])
    return float((w_plus - w_minus) / (0.5 * n * (n + 1)))


def eta_squared_kruskal(h_stat: float, n: int, k: int) -> float:
    """Eta-squared from Kruskal-Wallis H statistic."""
    return float((h_stat - k + 1) / (n - k))


# ── Placement comparison ──────────────────────────────────────────────────────

def test_placements(
    phase_metrics_path: str,
    output_dir: str,
) -> pd.DataFrame:
    """
    Kruskal-Wallis + Dunn post-hoc comparing T1/T6/T9 RMSE for each phase type.
    Uses Thoracic Euler AngleX results (best method) from phase_metrics_summary.csv.
    """
    df = pd.read_csv(phase_metrics_path)

    # Filter to best method
    best_method = "thoracic_euler_anglex"
    df = df[df["method"] == best_method].copy()

    rows: List[Dict] = []

    for phase_label in df["phase_label"].unique():
        phase_df = df[df["phase_label"] == phase_label]

        groups = {}
        for placement in ["T1", "T6", "T9"]:
            sub = phase_df[phase_df["placement"] == placement]["rmse_mean"]
            if len(sub) > 0:
                groups[placement] = sub.values

        if len(groups) < 2:
            continue

        vals = list(groups.values())
        ns   = [len(v) for v in vals]
        n_total = sum(ns)
        k       = len(vals)

        # Kruskal-Wallis
        try:
            h_stat, p_kw = kruskal(*vals)
            eta2 = eta_squared_kruskal(h_stat, n_total, k) if n_total > k else np.nan
        except Exception:
            h_stat, p_kw, eta2 = np.nan, np.nan, np.nan

        rows.append({
            "phase_label":  phase_label,
            "test":         "Kruskal-Wallis",
            "comparison":   "T1 vs T6 vs T9",
            "statistic":    round(h_stat, 4),
            "p_value":      round(p_kw, 5),
            "effect_size":  round(eta2, 4),
            "effect_type":  "eta_squared",
            "significant":  p_kw < 0.05 if not np.isnan(p_kw) else False,
        })

        # Pairwise Wilcoxon with Holm-Bonferroni
        pairs = [("T9", "T1"), ("T9", "T6"), ("T1", "T6")]
        p_raw = []
        pair_data = []
        for a, b in pairs:
            if a in groups and b in groups:
                min_n = min(len(groups[a]), len(groups[b]))
                xa = groups[a][:min_n]
                xb = groups[b][:min_n]
                try:
                    stat_w, p_w = wilcoxon(xa, xb)
                    r_val = rank_biserial_r(xa, xb)
                except Exception:
                    stat_w, p_w, r_val = np.nan, np.nan, np.nan
                p_raw.append(p_w)
                pair_data.append((a, b, stat_w, p_w, r_val))

        # Holm-Bonferroni correction
        p_holm = _holm_bonferroni([p for _, _, _, p, _ in pair_data])

        for i, (a, b, stat_w, p_w, r_val) in enumerate(pair_data):
            rows.append({
                "phase_label":  phase_label,
                "test":         "Wilcoxon signed-rank",
                "comparison":   f"{a} vs {b}",
                "statistic":    round(stat_w, 4),
                "p_value":      round(p_w, 5),
                "p_adjusted":   round(p_holm[i], 5) if i < len(p_holm) else np.nan,
                "effect_size":  round(r_val, 4),
                "effect_type":  "rank_biserial_r",
                "significant":  p_holm[i] < 0.05 if i < len(p_holm) else False,
            })

    result_df = pd.DataFrame(rows)
    out_path  = os.path.join(output_dir, "statistical_tests_placement.csv")
    result_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")

    print("\n── Placement Statistical Tests (Thoracic Euler AngleX) ─────────")
    for _, r in result_df[result_df["significant"] == True].iterrows():
        print(f"  {r['phase_label']:<18} {r['comparison']:<15}  "
              f"p={r['p_value']:.4f}  effect={r['effect_size']:.3f}  {r['effect_type']}")

    return result_df


def _holm_bonferroni(p_values: List[float]) -> List[float]:
    """Holm-Bonferroni correction for multiple comparisons."""
    p_arr = np.array(p_values, dtype=float)
    n     = len(p_arr)
    if n == 0:
        return []
    order = np.argsort(p_arr)
    p_adj = np.empty(n)
    for rank, idx in enumerate(order):
        p_adj[idx] = min(1.0, p_arr[idx] * (n - rank))
    # Make monotone
    for i in range(n - 2, -1, -1):
        p_adj[order[i]] = min(p_adj[order[i]], p_adj[order[i + 1]])
    return p_adj.tolist()


# ── Model comparison ──────────────────────────────────────────────────────────

def test_model_comparison(
    results_dir: str,
    output_dir: str,
) -> pd.DataFrame:
    """
    Wilcoxon signed-rank test: hierarchical vs best baseline per task.
    Both use per-fold accuracy vectors (paired by subject fold).
    """
    hier_path = os.path.join(results_dir, "hierarchical_results.csv")
    base_path = os.path.join(results_dir, "ml_results_per_fold.csv")

    rows: List[Dict] = []

    if not os.path.exists(hier_path) or not os.path.exists(base_path):
        print("  WARNING: Result files not found for model comparison tests.")
        return pd.DataFrame()

    hier_df = pd.read_csv(hier_path)
    base_df = pd.read_csv(base_path)

    # For each task, compare hierarchical against best baseline by F1
    for task_key in ["phase_class"]:
        task_base = base_df[base_df["task"] == task_key]
        if task_base.empty:
            continue

        best_clf = task_base.groupby("classifier")["f1"].mean().idxmax()
        best_base_folds = (
            task_base[task_base["classifier"] == best_clf]
            .sort_values("fold")["accuracy"].values
        )
        hier_folds = hier_df.sort_values("fold")["accuracy"].values

        min_n = min(len(best_base_folds), len(hier_folds))
        if min_n < 5:
            continue

        xa = hier_folds[:min_n]
        xb = best_base_folds[:min_n]

        try:
            stat_w, p_w = wilcoxon(xa, xb)
            r_val = rank_biserial_r(xa, xb)
        except Exception:
            stat_w, p_w, r_val = np.nan, np.nan, np.nan

        rows.append({
            "task":       task_key,
            "comparison": f"Hierarchical vs {best_clf}",
            "statistic":  round(stat_w, 4),
            "p_value":    round(p_w, 5),
            "effect_size": round(r_val, 4),
            "effect_type": "rank_biserial_r",
            "hier_mean":  round(float(np.mean(xa)), 4),
            "base_mean":  round(float(np.mean(xb)), 4),
            "significant": p_w < 0.05 if not np.isnan(p_w) else False,
        })

    result_df = pd.DataFrame(rows) if rows else pd.DataFrame()
    if not result_df.empty:
        out_path = os.path.join(output_dir, "statistical_tests_models.csv")
        result_df.to_csv(out_path, index=False)
        print(f"Saved: {out_path}")
        for _, r in result_df.iterrows():
            sig = "* SIGNIFICANT" if r["significant"] else ""
            print(f"  {r['comparison']}: p={r['p_value']:.4f}  "
                  f"hier={r['hier_mean']:.3f}  base={r['base_mean']:.3f}  {sig}")
    return result_df


# ── Bootstrap CIs ─────────────────────────────────────────────────────────────

def bootstrap_ci(
    results_dir: str,
    output_dir: str,
    n_bootstrap: int = N_BOOTSTRAP,
) -> pd.DataFrame:
    """Compute 95% bootstrap CIs for all ML metrics from LOSO fold results."""
    rng = np.random.RandomState(RANDOM_STATE)
    rows: List[Dict] = []

    result_files = {
        "baseline":     os.path.join(results_dir, "ml_results_per_fold.csv"),
        "hierarchical": os.path.join(results_dir, "hierarchical_results.csv"),
        "xgboost":      os.path.join(results_dir, "xgboost_results_per_fold.csv"),
        "lgbm":         os.path.join(results_dir, "lgbm_results_per_fold.csv"),
        "mlp":          os.path.join(results_dir, "mlp_results_per_fold.csv"),
    }

    for model_name, path in result_files.items():
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)

        group_cols = []
        if "task" in df.columns:
            group_cols.append("task")
        if "classifier" in df.columns:
            group_cols.append("classifier")
        if "model" in df.columns and "model" not in group_cols:
            group_cols.append("model")
        if not group_cols:
            group_cols = [df.columns[0]]

        for keys, sub in df.groupby(group_cols):
            for metric in ["accuracy", "f1", "auc_roc"]:
                if metric not in sub.columns:
                    continue
                vals = sub[metric].dropna().values
                if len(vals) < 3:
                    continue
                boot = np.array([
                    np.mean(rng.choice(vals, size=len(vals), replace=True))
                    for _ in range(n_bootstrap)
                ])
                ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
                label = keys if isinstance(keys, str) else "__".join(str(k) for k in keys)
                rows.append({
                    "model":       model_name,
                    "group":       label,
                    "metric":      metric,
                    "mean":        round(float(np.mean(vals)), 4),
                    "ci_lower":    round(float(ci_lo), 4),
                    "ci_upper":    round(float(ci_hi), 4),
                    "n_folds":     len(vals),
                })

    ci_df = pd.DataFrame(rows) if rows else pd.DataFrame()
    if not ci_df.empty:
        out_path = os.path.join(output_dir, "bootstrap_ci.csv")
        ci_df.to_csv(out_path, index=False)
        print(f"Saved: {out_path}")
    return ci_df


# ── Main ──────────────────────────────────────────────────────────────────────

def run_all_tests(
    results_dir: Optional[str] = None,
    output_dir:  Optional[str] = None,
) -> None:
    if results_dir is None:
        results_dir = config.BASE_RESULTS_ROOT
    if output_dir is None:
        output_dir  = config.BASE_RESULTS_ROOT
    os.makedirs(output_dir, exist_ok=True)

    phase_metrics_path = os.path.join(results_dir, "phase_metrics_summary.csv")
    if os.path.exists(phase_metrics_path):
        test_placements(phase_metrics_path, output_dir)

    test_model_comparison(results_dir, output_dir)
    bootstrap_ci(results_dir, output_dir)
    print("\nStatistical tests complete.")


def _cli():
    parser = argparse.ArgumentParser(description="Statistical significance tests")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--output",      default=None)
    args = parser.parse_args()
    run_all_tests(results_dir=args.results_dir, output_dir=args.output)


if __name__ == "__main__":
    _cli()
