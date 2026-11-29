<h1 align="center">MeterFlex: CTC-Free Autoregressive Water-Meter Digit Recognition</h1>

<p align="center">
  <a href="#models"><img alt="Models" src="https://img.shields.io/badge/Checkpoints-20%20Weights-ffd21e"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-1f6feb"></a>
  <a href="#reproducing-paper-statistics"><img alt="Reproducibility" src="https://img.shields.io/badge/Stats-Offline%20Reproducible-2ea44f"></a>
</p>

![MeterFlex parameter-vs-accuracy comparison](results/figures/fig_params_em.png)

MeterFlex repurposes the pretrained autoregressive (NRTR) branch of PP-OCRv4 into a CTC-free water-meter digit recogniser. A zero-initialised residual neck (PARN) refines the visual sequence memory, and two look-ahead heads vote with the main head at stride one via weighted consensus, while annealed frozen-teacher distillation stabilises fine-tuning on small meter datasets at zero inference cost.

This repository contains the training, evaluation, and statistical-validation code along with per-image prediction CSVs (`results/predictions/`), aggregated metrics (`results/metrics/`), and statistical reports (`results/stats/`). Raw dataset images are not distributed; checkpoints are hosted separately.

## Getting started

Install Python 3.10–3.12 with PaddlePaddle (`>=2.6`) and clone this repository:

```bash
pip install -r requirements.txt
```

To verify the installation, run the unit tests, and reproduce all Table 4 statistical tests offline (no dataset or GPU required):

```bash
python -m unittest discover -s tests -v
python src/infer.py --smoke-test
python scripts/run_statistical_validation.py
```

## Models

All variants are trained for 40 epochs across four random seeds (`42, 44, 45, 46`) starting from the 20-epoch PP-OCRv4 checkpoint. Mean ± SD exact-match accuracy (%) is reported on ViWMD (`N = 585`) and the re-labelled Yandex.Toloka cross-domain benchmark (`N = 1,145`).

| Variant | Config | Params | ViWMD Test EM (%) | Cross-domain EM (%) | Checkpoints |
|:---|:---|:---:|:---:|:---:|:---:|
| M0 (Base AR decoder) | `configs/meterflex_m0.yml` | 14.6M | 96.28 ± 1.06 | 94.63 ± 0.30 | `MeterFlex_M0_seed{42,44,45,46}.pdparams` |
| M1 (+ PARN neck) | `configs/meterflex_m1.yml` | 14.7M | 97.14 ± 0.16 | 95.63 ± 0.53 | `MeterFlex_M1_seed{42,44,45,46}.pdparams` |
| **M2 (MeterFlex, + MP consensus)** | `configs/meterflex_m2.yml` | 14.75M | **97.39 ± 0.58** | **95.94 ± 0.27** | `MeterFlex_M2_seed{42,44,45,46}.pdparams` |
| M3 (+ Attention guidance) | `configs/meterflex_m3.yml` | 14.75M | 96.75 ± 0.46 | 95.11 ± 0.83 | `MeterFlex_M3_seed{42,44,45,46}.pdparams` |
| 1D-Mixer-Only (`r = 0`) | `configs/meterflex_m2.yml --r0` | 14.7M | 97.14 ± 0.53 | 95.48 ± 0.98 | `MeterFlex_1DMixerOnly_seed{42,44,45,46}.pdparams` |

All checkpoints are hosted on Google Drive: [MeterFlex v1 checkpoints](https://drive.google.com/drive/folders/1-GrEt7Ip55lrPZXrrWWNO6ILa4mrhpfQ) (subfolder `MeterFlex_v1_checkpoints`) (20 MeterFlex weights, the 20-epoch PP-OCRv4 initialisation/teacher `ppocrv4_init_20ep.pdparams` with its training config, `SHA256SUMS.txt`, and `CHECKPOINT_REGISTRY.md`).

Place downloaded `.pdparams` files under `./checkpoints/` and verify integrity:

```bash
cd checkpoints && sha256sum -c SHA256SUMS.txt
```

## Training & Evaluation

Prepare your local dataset under `./data/` following [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md), and place the 20-epoch PP-OCRv4 initialisation/teacher checkpoint at `./checkpoints/ppocrv4_init_20ep.pdparams` (from the same Drive folder; SHA-256 `8dbe8380d95612687ef5a03e3f14de66be77723fafca8d527b7315ee3c53427b`).

- **Train a variant.** Pass the config and random seed (`--r0` disables PARN vertical row attention from step 0):

```bash
python src/train.py -c configs/meterflex_m2.yml --seed 42
python src/train.py -c configs/meterflex_m2.yml --seed 42 --r0
```

- **Evaluate a checkpoint.** Reports Exact Match (EM) and Character Error Rate (CER), and optionally writes per-image predictions to CSV (`image,gold,pred,correct`):

```bash
python src/eval.py \
  -c configs/meterflex_m2.yml \
  --checkpoint checkpoints/MeterFlex_M2_seed42.pdparams \
  --manifest data/manifests/test_list.txt \
  --image-root data/crops \
  --out-csv results/eval_test_s42.csv
```

## Reproducing Paper Statistics

All per-image predictions across seeds `42, 44, 45, 46` are included in `results/predictions/`. Running `scripts/run_statistical_validation.py` recomputes seed-level paired $t$-tests, 10,000-resample paired image bootstrap 95% CIs, per-seed and pooled exact McNemar tests, Holm–Bonferroni adjustments, and Levene variance tests, writing outputs to [`results/stats/table4_stats_4seed.md`](results/stats/table4_stats_4seed.md) and [`results/stats/table4_stats_4seed.json`](results/stats/table4_stats_4seed.json).

## Citation

```bibtex
@article{meterflex2026,
  title   = {MeterFlex: Repurposing Pretrained Autoregressive Scene-Text Decoders for Water-Meter Reading},
  author  = {MeterFlex Authors},
  year    = {2026},
  note    = {Under review}
}
```

## License

This project is released under the [Apache 2.0 License](LICENSE).
