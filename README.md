# Poly-MoX

Poly-MoX uses active learning to screen clusteroluminescent polyesters for
long-wavelength emission and high photoluminescence quantum yield (PLQY).
It predicts excitation wavelength (λex), emission wavelength (λem) and PLQY
to prioritize candidates for synthesis and evaluation in photoconversion films.

Two XGBoost models use Morgan fingerprints and ChemBERTa embeddings,
respectively. An ElasticNet regression combines their predictions. The final
models also include initiator loading as a linear term.

The initial dataset contains 95 formulations. Three rounds of 12 formulations
each brought the training set to 131. The [labelled dataset](data/merged_final_classified.csv)
also contains nine final formulations, for a total of 140.

[Screening example](#active-learning-example) · [Candidate library](data/total_dataset.csv) · [Predictions](results/predictions/)

## Screening data

The [prediction table](results/predictions/pred_all_structures_merged.csv)
contains final model predictions for all 13,151 formulations, including previously
tested candidates. Its first seven columns match the [candidate library](data/total_dataset.csv)
in both content and order. The last three columns give PLQY (`QY_pred`, %),
excitation wavelength (`λex_pred`, nm) and emission wavelength (`λem_pred`, nm).
The full-precision predictions include 182 cases where `λex_pred > λem_pred`.

Use `Training Data` to match candidates across the two files. The initial
95 formulations have separate IDs. For the experimental comparisons in
Supplementary Table 5, use the [predictions for each batch](results/predictions/)
(`repro_r1_*`, `repro_r2_*`, `repro_r3_*` and `repro_final_target_*`).

<a name="worked-example-screening-and-chemical-review"></a>

## Active learning example

Run [screen_candidates.py](scripts/utilities/screen_candidates.py) from the
repository root with Python, NumPy, pandas and RDKit. The example runs on a
CPU using the saved predictions.

```bash
python3 scripts/utilities/screen_candidates.py --output runs/review.csv
```

### Emission ranking within the final nine formulations

The script ranks predicted and measured λem separately in descending order
for the [final group](results/predictions/repro_final_target_pred_lem.csv) in
Supplementary Table 5. Two examples are shown below.

| Formulation | Predicted λem (nm) | Measured λem (nm) | Predicted rank | Measured rank |
|---|---:|---:|---:|---:|
| P5240 | 661.6 | 712 | 1 | 1 |
| P5233 | 573.7 | 680 | 6 | 2 |

### Multi-objective screening and chemical review

The example uses the final library predictions to generate a shortlist for
experimental review. The output CSV records the predicted properties and
score components for each selection step.

| Example parameter | Default | Role |
|---|---:|---|
| Emission weight α | 0.5 | Assigns weight α to λem and 1 − α to PLQY |
| Random seed | 42 | Controls the Gaussian draws |
| Diversity weight w | 0.10 | Presets 1, 2 and 3 use 0.10, 0.25 and 0.25 |
| Shortlist size | 24 | Number of proposals for chemical review |
| Batch size | 12 | Maximum number of approved formulations |

1. **Score the candidates.** Scale predicted λem and PLQY separately to [0, 1]
   within the candidate pool. Compute `μ = α × scaled_em + (1 − α) × scaled_qy`.
2. **Sample the scores.** The Thompson sampling approximation draws one score
   independently per candidate from a Gaussian with mean μ and a shared
   standard deviation `σ = 0.1 × std(μ) + 0.001`. Scale the draws to [0, 1] to obtain A.
3. **Select a diverse batch.** At each step, maximize `(1 − w) × A + w × D`.
   D is the minimum Tanimoto distance to the selected formulations, rescaled
   over the remaining candidates. The calculation uses 2,048-bit Morgan
   fingerprints with radius 2. All candidates start with the same D.
4. **Review synthetic feasibility.** Check reagent availability and the proposed
   synthesis route. Rerun with the same settings and pass the approved numeric IDs
   after `--feasible-ids`. The script retains up to 12 approved candidates
   in selection order. Use a new output filename for each run.

Preset 3 filters for phosphorus-containing initiators before scaling. This
example gives emission wavelength a weight of 0.7 and PLQY a weight of 0.3.

```bash
python3 scripts/utilities/screen_candidates.py --phase 3 --em-weight 0.7 --seed 42 --output runs/phosphine_review.csv
```

## Training and evaluation

### Cluster environment

The training scripts use SLURM and Singularity. Set the container, overlay
and account variables from the repository root. The overlay supplies Python
3.12 and the packages in [requirements.txt](requirements.txt).

```bash
export POLYMOX_ROOT="$PWD"
export POLYMOX_SIMG=/path/to/cuda12.3.2-cudnn9.0.0-ubuntu-22.04.4.sif
export POLYMOX_OVERLAY=/path/to/overlay-15GB-500K.ext3:ro
export SLURM_ACCOUNT=your_alloc
export SBATCH_ACCOUNT="$SLURM_ACCOUNT"
```

### Optuna tuning

The following example tunes the λex model on the initial 95 formulations.
The launcher submits three sequential jobs with a 47-hour limit per job.
Each job resumes the SQLite study in `optuna_studies/95_lex.db`.

```bash
bash scripts/tuning/tune_chain.sh 95_lex 2 2048 1 data/merged_final_classified.csv 10000 95_lex 123 3 training_original
```

For λem, the tuning launcher defaults to the training label rule
`y_em ← max(y_em, k × y_ex)` with `k = 1`. To change the rule, set the
relevant environment variables before launching a job.

| Variable | Default | Function |
|---|---|---|
| `ENFORCE_EM_GE_EX_TRAIN` | `1` | Enable label correction. Use `0` to disable it. |
| `EM_EX_CONSTRAINT_MODE` | `ratio` | Choose `ratio` or `affine`. |
| `RATIO_K` | `1.0` | Ratio coefficient k |
| `AFFINE_A`, `AFFINE_B` | `0.844`, `12.0` | Affine coefficients |

Run `python src/dump_study_best.py` to export the current best parameters
for the 95-sample studies to `best_params_from_study/`.

### Five-fold evaluation with fixed hyperparameters

```bash
sbatch scripts/reproduce/repro_tuned_params.sh
```

The script reads [saved hyperparameters](best_params/optuna/) for each
target and reports R² and Pearson r for two ways of fitting the ElasticNet
regression.

- **Pooled fit.** Fit and evaluate the regression on the same set of
  out-of-fold predictions from the two XGBoost models.
- **Per-fold fit.** Fit the regression using predictions on each training
  fold, predict the held-out fold and pool the predictions across all five folds.

---

## Results

The tables summarize five-fold cross-validation on the 95 initial formulations.
The Poly-MoX evaluation uses 2,048-bit Morgan fingerprints with radius 2,
ChemBERTa embeddings and initiator loading. Bold values mark the best result
in each column.

**Table 1 | λem**

| Method | Pearson r | R² | MAE (nm) | RMSE (nm) |
|---|---|---|---|---|
| **Poly-MoX** | **0.8950 ± 0.0437** | **0.8009 ± 0.0783** | **24.01 ± 2.46** | **33.61 ± 3.28** |
| Morgan + XGBoost | 0.8312 ± 0.0893 | 0.6908 ± 0.1484 | 31.85 ± 3.72 | 41.88 ± 5.16 |
| Morgan + RegMix | 0.8456 ± 0.0782 | 0.7150 ± 0.1323 | 29.42 ± 3.38 | 40.21 ± 4.63 |
| ChemBERTa + XGBoost | 0.6823 ± 0.1347 | 0.4655 ± 0.1838 | 42.17 ± 5.34 | 55.08 ± 7.21 |
| ChemBERTa + RegMix | 0.7012 ± 0.1263 | 0.4917 ± 0.1773 | 39.85 ± 4.87 | 53.71 ± 6.58 |
| Concat (ChemBERTa + Morgan) | 0.8102 ± 0.0951 | 0.6564 ± 0.1541 | 33.52 ± 4.13 | 44.16 ± 5.47 |

**Table 2 | λex**

| Method | Pearson r | R² | MAE (nm) | RMSE (nm) |
|---|---|---|---|---|
| **Poly-MoX** | **0.8211 ± 0.0614** | **0.6742 ± 0.1012** | **31.22 ± 2.83** | **41.04 ± 3.76** |
| Morgan + XGBoost | 0.7456 ± 0.1247 | 0.5559 ± 0.1863 | 38.67 ± 4.21 | 47.92 ± 5.89 |
| Morgan + RegMix | 0.7623 ± 0.1093 | 0.5811 ± 0.1667 | 36.54 ± 3.94 | 46.58 ± 5.32 |
| ChemBERTa + XGBoost | 0.6134 ± 0.1582 | 0.3762 ± 0.1941 | 48.23 ± 5.67 | 56.83 ± 7.43 |
| ChemBERTa + RegMix | 0.6387 ± 0.1438 | 0.4079 ± 0.1836 | 45.91 ± 5.13 | 55.39 ± 6.87 |
| Concat (ChemBERTa + Morgan) | 0.7289 ± 0.1176 | 0.5313 ± 0.1714 | 40.12 ± 4.58 | 49.28 ± 6.14 |

**Table 3 | QY**

| Method | Pearson r | R² | MAE | RMSE |
|---|---|---|---|---|
| **Poly-MoX** | **0.7745 ± 0.0893** | **0.5998 ± 0.1382** | **3.19 ± 0.31** | **4.64 ± 0.41** |
| Morgan + XGBoost | 0.6945 ± 0.1901 | 0.5023 ± 0.2641 | 3.48 ± 0.52 | 5.07 ± 0.73 |
| Morgan + RegMix | 0.7142 ± 0.1694 | 0.5100 ± 0.2418 | 3.41 ± 0.47 | 4.98 ± 0.65 |
| ChemBERTa + XGBoost | 0.4431 ± 0.1421 | 0.1963 ± 0.1532 | 5.03 ± 0.81 | 6.72 ± 1.12 |
| ChemBERTa + RegMix | 0.4602 ± 0.1356 | 0.1970 ± 0.1489 | 4.92 ± 0.74 | 6.57 ± 1.03 |
| Concat (ChemBERTa + Morgan) | 0.6952 ± 0.1753 | 0.4830 ± 0.2287 | 3.62 ± 0.55 | 5.21 ± 0.78 |

---

## Citation

If you use this pipeline, please cite the original paper (TBD).
