# AggReg-seq

Reference implementation and benchmark harness for **sequence-based spatial
transcriptomics (seqFISH)**, released with the AggReg manuscript.

This repository contains the part of the project that operates on seqFISH data:
the raw-data harmonisation steps, the controlled cell-to-spot aggregation
benchmark with known ground truth, the baseline adapters (PASTE, SLAT, coordinate
ICP), the evaluation code, the diagnostic analyses (mass / resolution / recovery),
and the AggReg model code used for training and ablation on this dataset.

The Visium (DLPFC) and Xenium–Visium parts of the manuscript are **not** in this
repository.

---

## Repository layout

```
AggReg-seq/
├── data/                     # harmonised seqFISH slices (351 genes)
│   ├── seqfish_s1.h5ad       # all optical planes, 17,770 cells
│   ├── seqfish_s1_z2.h5ad    # z-plane 2, 10,128 cells  (benchmark slice A)
│   └── seqfish_s1_z5.h5ad    # z-plane 5,  7,642 cells  (identity-disjoint shift slice)
├── scripts/                  # raw -> harmonised h5ad
│   ├── step1_seqfish.py      # filter, integer-count audit, write s1
│   └── step2_zplanes.py      # z-plane split + nearest-neighbour audit
├── aggsweep/                 # controlled aggregation benchmark
│   ├── simulate.py           # build slice pair B = aggregate(A) + known deformation
│   ├── baseline_icp.py       # coordinate-only rigid ICP (floor reference)
│   ├── paste_adapter.py      # PASTE with U / T / O mass settings
│   ├── slat_adapter.py       # scSLAT + optional quality-prior wrapper
│   ├── evaluate.py           # nTRE / PCK / hit / label-accuracy scoring
│   └── run_stage*.sh         # canonical run scripts
├── qc/                       # collapse / uniformity gate
├── round1_2026-11-10/        # resolution & mass diagnostics (SLAT vs PASTE)
├── results/2026-11-09/       # gap-recovery analysis (U / T / O / R)
├── preds/2026-11-09/         # scored predictions (CSV) + metadata sidecars
├── method/                   # AggReg model, training, evaluation, ablations
│   ├── aggreg/               # model, losses, OT operators, geometry refine
│   ├── configs/              # locked configs for every ablation arm
│   ├── baselines/            # cross-method scoring contract
│   └── REPORT_*.md           # per-experiment reports (incl. negative results)
└── docs/                     # data provenance and reproduction notes
```

---

## Requirements

Python 3.10 was used throughout. Core analysis only needs the scientific stack:

```
numpy>=1.26
scipy>=1.10
pandas>=2.0
anndata>=0.10
scikit-learn>=1.3
matplotlib>=3.7
pyyaml>=6.0
```

Additional, only for the method / baseline modules:

| Component | Package | Notes |
|---|---|---|
| `method/` | `torch>=2.1` | CUDA recommended; CPU works for the smoke tests |
| `aggsweep/paste_adapter.py` | [`paste`](https://github.com/raphael-group/paste) | `pip install paste-bio` |
| `aggsweep/slat_adapter.py` | `scSLAT` 0.3.0, `faiss-gpu` | third-party source is **not** bundled |
| `aggsweep/paste_adapter.py` (accel.) | `pot` | optional, for exact OT solvers |

```bash
pip install -r requirements.txt
```

`method/baselines/vendor/` (Spateo, STAligner, GPSA, …) is intentionally not
committed — it is ~330 MB of upstream code. Fetch it with
`python method/baselines/fetch_vendor.py`.

---

## Data preparation

`data/*.h5ad` are derived from the Open Problems seqFISH+ dataset
(Zenodo record [12785822](https://doi.org/10.5281/zenodo.12785822)). Each file
stores **raw integer counts** (no normalisation) in `X`, spatial coordinates in
`obsm["spatial"]`, and the expert annotation in `obs["celltype_mapped_refined"]`
(21 cell types).

| File | Cells | Genes | Role |
|---|---|---|---|
| `seqfish_s1.h5ad` | 17,770 | 351 | full slice, all z-planes |
| `seqfish_s1_z2.h5ad` | 10,128 | 351 | benchmark slice **A** |
| `seqfish_s1_z5.h5ad` | 7,642 | 351 | shift slice (different optical plane, identity-disjoint from z2) |

To rebuild them from the raw download (place the Zenodo `.h5ad` in
`data/openproblems_seqfish/` first):

```bash
python scripts/step1_seqfish.py     # -> data/seqfish_s1.h5ad
python scripts/step2_zplanes.py     # -> data/seqfish_s1_z2.h5ad, data/seqfish_s1_z5.h5ad
```

---

## Quick start

All commands are run from the repository root unless stated otherwise.

### 1. Build the controlled aggregation benchmark

Slice A is the single-cell-resolution slice; slice B is A aggregated into square
tiles of `factor × base_pitch` (counts **summed**), then rigidly deformed. Ground
truth for every cell of A is stored in `truth.npz`.

```bash
python aggsweep/simulate.py \
    --input data/seqfish_s1_z2.h5ad --out runs/seqfish_z2 \
    --n-cells 10128 --label-key celltype_mapped_refined \
    --factors 1 2 4 8 --deforms rigid mild --seeds 0 1 2
```

Smoke test first if you only want to check the environment:

```bash
python aggsweep/simulate.py --input data/seqfish_s1_z2.h5ad --out runs/_smoke \
    --factors 8 --deforms rigid --seeds 0
```

### 2. Run baselines and score them

```bash
python aggsweep/baseline_icp.py --runs runs/seqfish_z2
bash   aggsweep/run_stage2_paste.sh      # PASTE U / T / O (+ same-resolution control R)
python aggsweep/evaluate.py --runs runs/seqfish_z2 --min-label-count 100
```

Every method writes `pred_<method>.npy` of shape `(n_cells_A, 2)` — the predicted
position of each cell of A in B's frame — and `evaluate.py` picks up all
`pred_*.npy` in a run directory automatically.

### 3. Quality gate

```bash
python qc/collapse_check.py             # flags COLLAPSED / UNIFORM predictions
```

### 4. Diagnostics and gap-recovery analysis

```bash
python round1_2026-11-10/round1_e1.py           # E1 cell-count estimator accuracy
python round1_2026-11-10/round1_slat.py         # SLAT mass settings U / O / R
python results/2026-11-09/stage2_recovery.py    # recovery relative to U and R
```

### 5. AggReg model

```bash
cd method
python aggreg/data/build_manifest_shift.py \
    --input ../data/seqfish_s1_z5.h5ad \
    --reference-h5ad ../data/seqfish_s1_z2.h5ad \
    --manifest-root outputs/manifests_v0 --out-root outputs/manifests_shift_v0
python run_p3.py        --config configs/p5_cost.yaml
python eval_p5.py       --config configs/p5_cost.yaml --split shift_val
python run_r2_ablation.py --config configs/r2_ablation.yaml
```

Locked configurations for each ablation arm live in `method/configs/`; the
corresponding reports in `method/REPORT_*.md` record the exact command, seed,
budget and the decision taken afterwards (including the negative result on the
aggregation-residual cost head).

---

## Benchmark results

### Controlled aggregation, seqFISH z-plane 2 (10,128 cells, 24 runs)

`nTRE` = mean error / bounding-box diagonal (lower is better). Mean over three
seeds; `ceiling` places every cell at its true spot centre, `identity` does no
alignment at all.

| Deformation | Factor | identity | PASTE-U | PASTE-T | PASTE-O | ceiling |
|---|---|---|---|---|---|---|
| rigid | 1 | 0.0428 | 0.0036 | 0.0165 | 0.0015 | 0.0015 |
| rigid | 4 | 0.0667 | 0.0189 | 0.0182 | 0.0061 | 0.0061 |
| rigid | 8 | 0.0604 | 0.0232 | 0.0202 | 0.0122 | 0.0121 |
| mild  | 4 | 0.0721 | 0.0200 | 0.0195 | 0.0064 | 0.0061 |
| mild  | 8 | 0.0634 | 0.0283 | 0.0241 | 0.0147 | 0.0122 |

Two readings matter here and are reported separately in the paper:

* the gap between `PASTE-U` (uniform cell mass) and `PASTE-O` (oracle cell
  counts) grows with the aggregation factor — the mass prior, not the matcher,
  carries most of the degradation at f4–f8;
* `PASTE-T` (counts as mass) barely moves with the factor, which is why the
  count-based prior is not a substitute for a cell-count prior.

Full per-run numbers: `preds/2026-11-09/seqfish_z2/results_per_run.csv`
(aggregated: `results_summary.csv`).

### Round 1: is the mass effect method-general? (SLAT vs PASTE)

| Question | Metric | Setting | Value |
|---|---|---|---|
| Q1 recovery (nTRE) | (U−O)/(U−R) | SLAT, f8 | **−0.572** (95% CI −0.824…−0.391) |
| Q1 recovery (nTRE) | same definition | PASTE, f8 | **+0.933** (0.893…1.004) |
| Q2 Spearman(E1, n_cells) | E1 estimator | f8 | 0.810 (CI 0.791…0.828, marginal) |
| Q2 recovery_E1 (nTRE) | (U−E1)/(U−O) | PASTE, f8 | 0.270 (criterion ≥0.5 → **not met**) |

The answer to Q1 is **no**: the quality-prior wrapper cannot repair SLAT
(recovery is negative), so the mass effect is not a cross-method phenomenon.
Q2 is **partial**: the E1 estimator tracks true cell counts, but substituting it
for the oracle only recovers 27 % of the gap. See `round1_2026-11-10/REPORT.md`
for the per-seed table and the λ sensitivity analysis.

---

## Known limitations

* Slices A and B come from the **same** tissue section, so the benchmark measures
  degradation caused by aggregation itself, not by technical batch effects; it is
  an upper bound for any method.
* `aggsweep`'s ICP baseline only sees coordinates and can pick the wrong rotation
  on near-symmetric tissue outlines; it is a floor, not a competitive baseline.
* The shift slice is z-plane 5 of the same embryo: cell identities are disjoint
  from z2, but it is **not** an independent tissue region.
* Absolute errors on single-cell recovery remain far from the ceiling at f8; the
  reported ranking is only meaningful together with the ceiling/identity rows.

## Data and code availability

* Raw seqFISH+ data: Open Problems / Zenodo 12785822 (CC-BY 4.0).
* This repository: code and derived `.h5ad` files; no third-party model weights.
* Large intermediate arrays (`runs/`, ~91 MB of `pred_*.npy` and per-run `B.h5ad`)
  are regenerated by the commands above and are not committed.

## Citation

```bibtex
@article{aggreg2026,
  title  = {AggReg: aggregation-consistent registration for spatial transcriptomics},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```

## Contact

Issues and questions: please open a GitHub issue.

## License

MIT — see `LICENSE`. Third-party baselines (PASTE, scSLAT, Spateo, …) keep their
own licences and are installed from upstream, not vendored here.
