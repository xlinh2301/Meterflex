# MeterFlex v5 statistical analysis

Strict exact-string EM; seeds 42/44/45/46; pp means percentage points. Bootstrap intervals use 10,000 paired image resamples with seed 20261125. McNemar counts are (b=first model correct only, c=second model correct only); all listed McNemar p-values are two-sided exact binomial tests.

## A. Cascade vs. cascade

For each threshold and split, the seed-level paired t-test reports MeterFlex cascade minus control in pp (df=3), with the count of positive seed differences; each seed McNemar compares the cascades image by image, and the pooled bootstrap resamples images while averaging the four seed outcomes.

| θ | Control cascade | Split | Seed mean Δ pp | t(df=3), p | + seeds | Pooled image Δ [95% CI] pp | Seed McNemar b/c, p |
|---:|---|---|---:|---:|---:|---:|---|
| 0.99 | PP-OCRv4 CTC +40 ep | test | 0.51 | 2.449, 0.0917 | 3/4 | 0.51 [0.00, 1.03] | 2/2, p=1.00; 6/3, p=0.508; 6/3, p=0.508; 10/4, p=0.180 |
| 0.99 | PP-OCRv4 CTC +40 ep | cross | 0.61 | 2.312, 0.104 | 4/4 | 0.61 [0.17, 1.07] | 16/8, p=0.152; 15/11, p=0.557; 9/8, p=1.00; 18/3, p=0.00149 |
| 0.99 | PP-OCRv4 NRTR +40 ep | test | 0.60 | 2.941, 0.0605 | 4/4 | 0.60 [0.09, 1.11] | 4/2, p=0.688; 11/4, p=0.118; 5/3, p=0.727; 8/5, p=0.581 |
| 0.99 | PP-OCRv4 NRTR +40 ep | cross | 0.48 | 2.668, 0.0758 | 4/4 | 0.48 [0.07, 0.92] | 18/9, p=0.122; 16/13, p=0.711; 9/8, p=1.00; 14/5, p=0.0636 |
| 0.99 | M0 | test | 0.51 | 2.216, 0.114 | 4/4 | 0.51 [0.09, 0.98] | 9/2, p=0.0654; 4/2, p=0.688; 4/2, p=0.688; 4/3, p=1.00 |
| 0.99 | M0 | cross | 0.68 | 2.916, 0.0617 | 4/4 | 0.68 [0.33, 1.05] | 13/5, p=0.0963; 8/7, p=1.00; 11/3, p=0.0574; 16/2, p=0.00131 |
| 0.98 | PP-OCRv4 CTC +40 ep | test | 0.38 | 1.567, 0.215 | 2/4 | 0.38 [-0.04, 0.85] | 2/2, p=1.00; 6/3, p=0.508; 3/3, p=1.00; 9/3, p=0.146 |
| 0.98 | PP-OCRv4 CTC +40 ep | cross | 0.46 | 2.605, 0.0800 | 4/4 | 0.46 [0.09, 0.85] | 11/6, p=0.332; 12/10, p=0.832; 9/6, p=0.607; 14/3, p=0.0127 |
| 0.98 | PP-OCRv4 NRTR +40 ep | test | 0.47 | 2.091, 0.128 | 3/4 | 0.47 [0.00, 0.94] | 3/2, p=1.00; 9/4, p=0.267; 3/3, p=1.00; 8/3, p=0.227 |
| 0.98 | PP-OCRv4 NRTR +40 ep | cross | 0.28 | 2.100, 0.127 | 3/4 | 0.28 [-0.07, 0.66] | 13/7, p=0.263; 11/12, p=1.00; 9/6, p=0.607; 9/4, p=0.267 |
| 0.98 | M0 | test | 0.26 | 1.732, 0.182 | 3/4 | 0.26 [-0.09, 0.64] | 5/1, p=0.219; 3/2, p=1.00; 3/2, p=1.00; 3/3, p=1.00 |
| 0.98 | M0 | cross | 0.52 | 2.882, 0.0634 | 4/4 | 0.52 [0.22, 0.85] | 10/3, p=0.0923; 7/6, p=1.00; 7/2, p=0.180; 13/2, p=0.00739 |

## B. Main standalone comparisons

MeterFlex is the first arm in every comparison. Entries give the paired image bootstrap difference and 95% CI in pp, its two-sided bootstrap p-value, then per-seed exact McNemar b/c counts and p-values; Holm adjustment covers all six model-by-split bootstrap p-values.

| Control | Split | Bootstrap Δ [95% CI] pp; p | Holm p | Seed McNemar b/c, p (42; 44; 45; 46) |
|---|---|---:|---:|---|
| PP-OCRv6 Small +40 ep | test | 0.51 [-0.38, 1.41], p=0.290 | 0.290 | 11/14, p=0.690; 15/6, p=0.0784; 10/6, p=0.454; 15/13, p=0.851 |
| PP-OCRv6 Small +40 ep | cross | 1.24 [0.46, 2.05], p=0.00240 | 0.0120 | 51/26, p=0.00587; 45/26, p=0.0319; 37/29, p=0.389; 26/21, p=0.560 |
| PP-OCRv6 Small 20 ep | test | 0.90 [-0.04, 1.92], p=0.0756 | 0.189 | 16/12, p=0.572; 14/8, p=0.286; 17/6, p=0.0347; 11/11, p=1.00 |
| PP-OCRv6 Small 20 ep | cross | 0.90 [0.02, 1.77], p=0.0446 | 0.178 | 40/30, p=0.282; 34/32, p=0.902; 29/25, p=0.683; 44/19, p=0.00223 |
| PP-OCRv4 CTC +40 ep | test | 0.64 [0.00, 1.32], p=0.0630 | 0.189 | 8/8, p=1.00; 10/7, p=0.629; 10/6, p=0.454; 17/9, p=0.169 |
| PP-OCRv4 CTC +40 ep | cross | 1.92 [1.22, 2.64], p=<0.001 | 0.00120 | 47/23, p=0.00558; 35/15, p=0.00660; 31/20, p=0.161; 46/13, p=<0.001 |

## C. Sequence-length accuracy

Length accuracy counts predictions with the same character count as the gold label, irrespective of digit identity. The bootstrap difference is MeterFlex minus control in pp; McNemar compares these per-image length-correct indicators.

| Control | Split | MeterFlex seed % (42/44/45/46); mean | Control seed % (42/44/45/46); mean | Bootstrap Δ [95% CI] pp | Seed McNemar b/c, p (42; 44; 45; 46) |
|---|---|---|---|---:|---|
| PP-OCRv4 CTC 20 ep | test | 98.80 / 99.32 / 99.32 / 99.32; 99.19 | 98.80 / 99.49 / 98.29 / 98.46; 98.76 | 0.43 [-0.17, 1.03] | 3/3, p=1.00; 2/3, p=1.00; 6/0, p=0.0312; 8/3, p=0.227 |
| PP-OCRv4 CTC 20 ep | cross | 99.21 / 98.78 / 99.13 / 99.13; 99.06 | 98.08 / 97.38 / 96.77 / 96.51; 97.18 | 1.88 [1.40, 2.40] | 17/4, p=0.00720; 23/7, p=0.00522; 28/1, p=<0.001; 32/2, p=<0.001 |
| PP-OCRv6 Small +40 ep | test | 98.80 / 99.32 / 99.32 / 99.32; 99.19 | 99.32 / 98.80 / 99.66 / 99.32; 99.27 | -0.09 [-0.68, 0.47] | 3/6, p=0.508; 6/3, p=0.508; 1/3, p=0.625; 3/3, p=1.00 |
| PP-OCRv6 Small +40 ep | cross | 99.21 / 98.78 / 99.13 / 99.13; 99.06 | 97.64 / 97.99 / 98.08 / 97.90; 97.90 | 1.16 [0.68, 1.66] | 23/5, p=0.000912; 14/5, p=0.0636; 16/4, p=0.0118; 18/4, p=0.00434 |

## D. PARSeq seed 42 cross-domain

Evaluated seed 42 from the existing checkpoint on the curated cross set using the same 32×128 bicubic resize, tensor conversion, and 0.5 normalization as `run_parseq_4seed.py`; inference ran on CPU. PARSeq cross EM is 42: 92.31%, 44: 94.15%, 45: 93.62%, 46: 93.80% (mean 93.47%, SD 0.80%) and CER is 42: 2.30%, 44: 1.31%, 45: 1.38%, 46: 1.41% (mean 1.60%, SD 0.47%; sample SD, ddof=1; seed 44–46 metrics use their saved `result.json` values at 2-decimal precision). MeterFlex-minus-PARSeq seed-paired EM difference is 2.47 pp, t(3)=6.205, p=0.00844, positive in 4/4 seeds.

### Exact commands

```sh
python scripts/run_statistical_validation.py
```

The analysis script performs CPU-only PARSeq inference for seed 42 when the checkpoint is present; it does not train.
