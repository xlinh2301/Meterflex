#!/usr/bin/env python3
"""Offline statistical validation for Table 4 (Architectural Ablation) from prediction CSVs.

Reproduces seed-level paired t-tests, 10,000-resample paired image bootstrap 95% CIs,
per-seed & pooled exact McNemar tests, Holm-Bonferroni adjustments, and Levene variance
checks without requiring raw dataset images or GPUs.
"""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, ttest_1samp, levene

REPO_ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = REPO_ROOT / "results" / "predictions"
OUT_DIR = REPO_ROOT / "results" / "stats"
SEEDS = (42, 44, 45, 46)
SPLITS = ("test", "cross")
BOOTSTRAPS = 10_000
BOOT_SEED = 20261125


def load_model(model: str, split: str):
    if model == "M2":
        p = PRED_DIR / f"m2_predictions_{split}_v2.csv"
    elif model == "1D-Mixer-Only":
        p = PRED_DIR / f"1D_Mixer_Only_{split}.csv"
    else:
        p = PRED_DIR / f"{model}_{split}.csv"

    with p.open() as f:
        rows = list(csv.DictReader(f))
    ids = [Path(r["image"]).name if split == "cross" else r["image"] for r in rows]
    gold = [r["gold"] for r in rows]
    preds = {s: [r[f"pred_s{s}"] for r in rows] for s in SEEDS}
    return ids, gold, preds


def paired_bootstrap(diff_mat, rng):
    arr = np.asarray(diff_mat, dtype=float)
    observed = float(arr.mean()) * 100.0
    n = arr.shape[0]
    idx = rng.integers(0, n, size=(BOOTSTRAPS, n))
    boot = arr[idx].mean(axis=(1, 2)) * 100.0
    lo, hi = np.quantile(boot, [0.025, 0.975])
    centered = boot - observed
    tail_lo = (1 + int((centered <= -abs(observed)).sum())) / (BOOTSTRAPS + 1)
    tail_hi = (1 + int((centered >= abs(observed)).sum())) / (BOOTSTRAPS + 1)
    p = min(1.0, 2.0 * min(tail_lo, tail_hi))
    return observed, float(lo), float(hi), float(p)


def mcnemar_exact(c_a, c_b):
    b = sum(a and not bb for a, bb in zip(c_a, c_b))
    c = sum(bb and not a for a, bb in zip(c_a, c_b))
    n = b + c
    p = float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue) if n else 1.0
    return {"b": b, "c": c, "p": p}


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models = ["M0", "M1", "M2", "1D-Mixer-Only", "M3"]
    data = {}
    for split in SPLITS:
        ref_ids, ref_gold = None, None
        for m in models:
            ids, gold, preds = load_model(m, split)
            if ref_ids is None:
                ref_ids, ref_gold = ids, gold
            else:
                assert ids == ref_ids and gold == ref_gold, (m, split, "alignment mismatch")
            ems = [sum(p == g for p, g in zip(preds[s], gold)) / len(gold) * 100.0 for s in SEEDS]
            data[(m, split)] = {
                "gold": gold,
                "preds": preds,
                "correct": {s: [p == g for p, g in zip(preds[s], gold)] for s in SEEDS},
                "ems": ems,
                "mean_em": float(np.mean(ems)),
                "sd_em": float(np.std(ems, ddof=1)),
            }

    comparisons = [
        ("M0 -> M1 (+PARN)", "M1", "M0"),
        ("M1 -> M2 (+MP heads, consensus)", "M2", "M1"),
        ("M0 -> M2 (full architecture)", "M2", "M0"),
        ("1D-Mixer-Only -> M2 (+row attention)", "M2", "1D-Mixer-Only"),
        ("M2 -> M3 (+attention guide)", "M3", "M2"),
    ]

    rng = np.random.default_rng(BOOT_SEED)
    out = {"seeds": list(SEEDS), "bootstraps": BOOTSTRAPS, "models": {}, "comparisons": {}}

    for m in models:
        out["models"][m] = {
            sp: {
                "seed_ems": [round(x, 4) for x in data[(m, sp)]["ems"]],
                "mean_em": round(data[(m, sp)]["mean_em"], 4),
                "sd_em": round(data[(m, sp)]["sd_em"], 4),
            }
            for sp in SPLITS
        }

    for sp in SPLITS:
        rows = []
        for label, m_hi, m_lo in comparisons:
            d_hi, d_lo = data[(m_hi, sp)], data[(m_lo, sp)]
            seed_diffs = [a - b for a, b in zip(d_hi["ems"], d_lo["ems"])]
            t_res = ttest_1samp(seed_diffs, 0.0)
            diff_mat = np.column_stack([
                np.array(d_hi["correct"][s], dtype=int) - np.array(d_lo["correct"][s], dtype=int)
                for s in SEEDS
            ])
            obs, ci_lo, ci_hi, p_boot = paired_bootstrap(diff_mat, rng)
            mcn = {str(s): mcnemar_exact(d_hi["correct"][s], d_lo["correct"][s]) for s in SEEDS}
            c_hi_pool = [x for s in SEEDS for x in d_hi["correct"][s]]
            c_lo_pool = [x for s in SEEDS for x in d_lo["correct"][s]]
            mcn_pool = mcnemar_exact(c_hi_pool, c_lo_pool)
            rows.append({
                "label": label,
                "first": m_hi,
                "second": m_lo,
                "seed_mean_diff_pp": float(np.mean(seed_diffs)),
                "seed_t": float(t_res.statistic),
                "seed_p": float(t_res.pvalue),
                "pos_seeds": int(sum(x > 0 for x in seed_diffs)),
                "boot_diff_pp": obs,
                "boot_ci95": [ci_lo, ci_hi],
                "boot_p": p_boot,
                "mcnemar_per_seed": mcn,
                "mcnemar_pooled": mcn_pool,
            })

        holm_boot = holm([r["boot_p"] for r in rows])
        holm_seed = holm([r["seed_p"] for r in rows])
        for r, hb, hs in zip(rows, holm_boot, holm_seed):
            r["boot_holm_p"] = hb
            r["seed_holm_p"] = hs
        out["comparisons"][sp] = rows

    lev_cross = levene(data[("M2", "cross")]["ems"], data[("1D-Mixer-Only", "cross")]["ems"], center="median")
    out["levene_m2_vs_1dmixer_cross"] = {"stat": float(lev_cross.statistic), "p": float(lev_cross.pvalue)}

    (OUT_DIR / "table4_stats_4seed.json").write_text(json.dumps(out, indent=2))

    md = ["# Table 4 Statistical Validation (4 seeds: 42, 44, 45, 46)\n"]
    for sp in SPLITS:
        md.append(f"## Split: {sp} (N={len(data[('M0', sp)]['gold'])})\n")
        md.append("| Comparison | Seed Δ pp | Seed t(3), p | Holm p (seed) | Pooled Image Δ [95% CI] pp | Boot p | Holm p (boot) | Pooled McNemar b/c, p |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for r in out["comparisons"][sp]:
            mp = r["mcnemar_pooled"]
            md.append(
                f"| {r['label']} | {r['seed_mean_diff_pp']:+.2f} | {r['seed_t']:.3f}, {r['seed_p']:.4f} | {r['seed_holm_p']:.4f} | "
                f"{r['boot_diff_pp']:+.2f} [{r['boot_ci95'][0]:+.2f}, {r['boot_ci95'][1]:+.2f}] | {r['boot_p']:.5f} | {r['boot_holm_p']:.5f} | "
                f"{mp['b']}/{mp['c']}, p={mp['p']:.5f} |"
            )
        md.append("")
    md.append(f"Levene (median) variance test M2 vs 1D-Mixer-Only (cross): F={out['levene_m2_vs_1dmixer_cross']['stat']:.3f}, p={out['levene_m2_vs_1dmixer_cross']['p']:.4f}\n")
    (OUT_DIR / "table4_stats_4seed.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
