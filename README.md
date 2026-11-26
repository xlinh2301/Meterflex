# MeterFlex: Training, Evaluation & Reproducibility Release

Official training, evaluation, and statistical validation code for **MeterFlex**.

> **Note on Dataset & Checkpoints:**  
> - **No raw dataset images** are included in this repository. See [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) for the expected directory layout and manifest schema.  
> - **Pretrained checkpoints** (`.pdparams`, ~29 MB each) are stored separately (see `CHECKPOINT_REGISTRY.md` in the checkpoint bundle).  
> - **Evaluation results** (per-image prediction CSVs, aggregated JSON metrics, statistical validation tables, and result plots) are included under [`results/`](results/).

---

## 1. Repository Structure

```text
release_meterflex_v1_github/
├── README.md
├── LICENSE
├── CITATION.bib
├── requirements.txt
├── configs/                         # Training/eval configs (M0, M1, M2, M3, teacher) & digit dict
│   ├── digits.txt
│   ├── meterflex_m0.yml
│   ├── meterflex_m1.yml
│   ├── meterflex_m2.yml
│   ├── meterflex_m3.yml
│   └── ppocrv4_teacher.yml
├── docs/
│   └── DATA_FORMAT.md               # Expected dataset layout & manifest format
├── results/
│   ├── predictions/                 # Per-image predictions (CSV) across 4 seeds (42, 44, 45, 46)
│   ├── metrics/                     # Aggregated JSON evaluation metrics
│   ├── stats/                       # Paired bootstrap, McNemar, Holm-Bonferroni & Levene reports
│   └── figures/                     # Result plots (PNG / PDF)
├── scripts/
│   └── run_statistical_validation.py # Offline statistical validation from prediction CSVs
├── src/
│   ├── architectures/
│   │   ├── pacer_net_v2/            # PARN residual neck (parn.py)
│   │   └── flex_reader/             # MeterFlexModel, MeterFlexHead, MeterFlexLoss, decode
│   ├── train.py                     # Reproducible training entry point
│   ├── eval.py                      # Evaluation & CSV prediction export entry point
│   └── infer.py                     # Forward-pass smoke test
└── vendor/
    └── PaddleOCR/                   # Minimal PaddleOCR runtime with MeterFlex hooks
```

---

## 2. Environment Setup

Tested with Python 3.10–3.12 and PaddlePaddle >= 2.6 / 3.0.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3. Training

Prepare your local dataset under `./data/` following [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) and place the 20-epoch PP-OCRv4 starting checkpoint at `./checkpoints/ppocrv4_init_20ep.pdparams`.

```bash
# Train full MeterFlex (M2) with seed 42
python src/train.py -c configs/meterflex_m2.yml --seed 42

# Train ablation variants
python src/train.py -c configs/meterflex_m0.yml --seed 42
python src/train.py -c configs/meterflex_m1.yml --seed 42
python src/train.py -c configs/meterflex_m3.yml --seed 42
python src/train.py -c configs/meterflex_m2.yml --seed 42 --r0   # 1D-Mixer-Only
```

---

## 4. Evaluation

Evaluate any checkpoint on a manifest and export per-image predictions to CSV:

```bash
python src/eval.py \
  -c configs/meterflex_m2.yml \
  --checkpoint checkpoints/MeterFlex_M2_seed42.pdparams \
  --manifest data/manifests/test_list.txt \
  --image-root data/crops \
  --out-csv results/eval_test_s42.csv
```

Verify downloaded checkpoints first with:

```bash
cd checkpoints && sha256sum -c SHA256SUMS.txt
```

---

## 5. Offline Statistical Validation & Smoke Test (No Dataset or GPU Required)

```bash
# 1. Verify PARN module forward pass
python src/infer.py --smoke-test

# 2. Reproduce Table 4 statistical validation (Paired Bootstrap, Exact McNemar, Holm, Levene)
python scripts/run_statistical_validation.py
```

Outputs are written to [`results/stats/table4_stats_4seed.md`](results/stats/table4_stats_4seed.md) and [`results/stats/table4_stats_4seed.json`](results/stats/table4_stats_4seed.json).
