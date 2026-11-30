# Stability-Aware Model Selection and Fusion for Multiple Instance Learning in Digital Pathology

**CSDS/EBME 463 — Project 2 | Case Western Reserve University | December 2026**  
**Authors:** Aydin Gurudutt and Donthula Karthikraj

This repository contains the original reproduction and subsequent extensions of a multiple instance learning (MIL) model-merging study for digital pathology. We evaluated **ABMIL, CLAM, and DSMIL** on **CAMELYON16** using pre-extracted ResNet18 patch features, examining whether checkpoint-stability-aware selection and alternative fusion techniques improve prediction quality or consistency.

**Overall finding:** Stability-aware selection reduced CLAM's *observed* across-seed held-out test AUC standard deviation from **0.0566 to 0.0259**, but also decreased mean test AUC from **0.7279 to 0.7103**. DSMIL and ABMIL showed little change under the primary selection comparison. Exploratory stability-weighted merging improved ABMIL's **validation** AUC by **0.0071**; heterogeneous ensembling and greedy model soups showed no consistent validation improvement. These descriptive, three-seed results do **not** establish a general performance or reliability advantage.

## Quick navigation

- [Dataset and provenance](#dataset-and-provenance)
- [Experiments and methodology](#experiments-and-methodology)
- [Results](#results)
- [Four consolidated tables](#consolidated-paper-tables)
- [Figures](#figures)
- [Code and repository structure](#code-and-repository-structure)
- [Reproducibility and verification](#reproducibility-and-verification)
- [Limitations](#limitations)
- [Attribution and references](#attribution-and-references)

## Dataset and provenance

**Task:** Binary slide-level classification of breast cancer lymph-node metastases on CAMELYON16.

**Input source:** Publicly available *pre-extracted* 512-dimensional ResNet18 patch embeddings from [Raymvp12/focusmil-camelyon16](https://huggingface.co/datasets/Raymvp12/focusmil-camelyon16). The project **did not extract these embeddings from raw whole-slide images**. The original reproduction downloaded HDF5 feature collections, grouped patches by slide ID, validated slide names and labels, and exported slide-level CSV feature bags.

| Split | Number of slides | Role |
|---|---:|---|
| Training | 215 | Fit MIL models and generate candidate checkpoints |
| Validation | 54 | Select candidates/checkpoints and evaluate exploratory fusions |
| Held-out test | 128 | Report primary standalone/TIES/stability-aware results |
| **Total** | **397** | |

The original training collection was split 80/20 with stratification and \`random_state=42\`; the source dataset's separately named validation collection was reserved as the project's test split. Preprocessing and split checks established **slide-file** disjointness, **not patient-level** independence. The held-out test set contains **46 positive and 82 negative slides**; the validation split contains **22 positive and 32 negative slides**.

Key preparation scripts: [\`feature_extract.py\`](feature_extract.py), [\`con_H5-cv.py\`](con_H5-cv.py), [\`Dataset_verify.py\`](Dataset_verify.py), and [\`check_slide.py\`](check_slide.py).

## Experiments and methodology

### 1. Original MIL reproduction

Donthula Karthikraj reproduced initial **ABMIL, CLAM, and DSMIL** training workflows using the code and methods associated with Mammadov et al.'s MICCAI 2025 MIL merging study. Original training, checkpoints, logs, and model preparation provided the starting point for the subsequent extensions. **Historical single-run reproduction numbers use a different protocol and must not be compared directly with the newer three-seed tables.**

### 2. Primary comparison: standalone, baseline TIES, stability-aware TIES

For each architecture and seed **1, 2, 3**, five candidate models were generated and their early validation AUC histories examined. The three evaluated approaches were:

- **Standalone:** choose the best candidate by mean/weighted-mean early validation AUC and continue it without merging.
- **Baseline TIES:** select the top three candidates by early validation AUC and merge their task-vector parameter updates relative to shared initialization.
- **Stability-aware TIES:** select the top three candidates using their average validation AUC *minus* a checkpoint-variation penalty, then merge using the corresponding TIES-style procedure.

Selection score:

\`\`\`text
S_i = μ_i − λ σ_i
\`\`\`

Here \`μ_i\` is mean or checkpoint-weighted mean early validation ROC AUC for candidate \`i\`, \`σ_i\` is its checkpoint-level standard deviation, and \`λ\` controls the penalty. Baseline selection uses \`λ = 0\`; stability-aware selection uses **0.5 (CLAM), 5.0 (DSMIL), and 2.0 (ABMIL)**.

- **CLAM:** five early checkpoints are weighted equally.
- **DSMIL:** only the last two of five early checkpoints have nonzero selection weights.
- **ABMIL:** its separate candidate/continuation protocol uses the unweighted mean and population standard deviation of five early AUC measurements, with a stability penalty of 2.0.

TIES-style merging resolves sign conflicts among parameter updates; architecture-specific trimming behavior differs (the CLAM and ABMIL procedures use a full keep fraction, while DSMIL uses a 0.5 keep fraction in the corresponding weighted-merging reconstruction). Selected checkpoints underwent **two effective continuation epochs** because the implementation runs \`range(1, num_epochs)\` with \`--num_epochs 3\`. Checkpoints were chosen by validation AUC before test evaluation.

**Protocol warning:** CLAM and DSMIL belong to the original matched extension; ABMIL was implemented and evaluated separately. Cross-architecture held-out comparisons are **descriptive**, not fully controlled architecture benchmarks.

### 3. Weighted TIES-style parameter fusion — validation only

For each architecture and seed, the same three baseline-selected candidates were merged under:

1. **Equal-weight TIES reference**.
2. **AUC-weighted TIES:** normalize candidate mean validation AUC scores with softmax.
3. **Stability-weighted TIES:** normalize \`μ − λσ\` scores with softmax.

The weighting experiments used a fixed exploratory softmax temperature of **0.02**, preserved candidates and architecture-specific merge settings within each comparison, and tested the resulting model variants on the **54-slide validation set only**. No held-out test benefit is claimed for these two new weighted methods.

Sources: [\`prepare_abmil_weighted_fusions.py\`](prepare_abmil_weighted_fusions.py), [\`prepare_other_weighted_fusions.py\`](prepare_other_weighted_fusions.py), [\`final_results/weighted_fusion_validation_results.csv\`](final_results/weighted_fusion_validation_results.csv).

### 4. Experiment A: cross-architecture probability ensembles — validation only

Instead of merging parameters, this experiment averaged the prediction probabilities of different architectures:

- CLAM alone: \`p_CLAM\`
- CLAM + ABMIL: \`(p_CLAM + p_ABMIL) / 2\`
- CLAM + ABMIL + DSMIL: \`(p_CLAM + p_ABMIL + p_DSMIL) / 3\`

The same three seed IDs were evaluated for **standalone** and **baseline-fusion** checkpoint families: **18 method/family/seed AUC results**, all on the **54-slide validation set**. The ensemble uses fixed equal probabilities, not tuned weighting.

Sources: [\`EXPERIMENT_A_README.md\`](EXPERIMENT_A_README.md), [\`experiment_a_ensemble.py\`](experiment_a_ensemble.py), [\`experiment_a_outputs/validation_summary.csv\`](experiment_a_outputs/validation_summary.csv).

### 5. Experiment B: greedy model soups — validation only

For each architecture and seed, five existing checkpoints were evaluated on validation; the best candidate started the soup. Other candidate weights were averaged **within the same architecture and seed**, and a candidate was retained only if its inclusion strictly increased validation AUC. No additional training or held-out inference followed soup construction.

This produced **nine architecture/seed comparisons**: CLAM, ABMIL, and DSMIL × seeds 1–3.

Sources: [\`experiment_b_greedy_soup.py\`](experiment_b_greedy_soup.py), [\`final_results/experiment_b_summary.csv\`](final_results/experiment_b_summary.csv), [\`experiment_b_outputs/\`](experiment_b_outputs/).

## Results

**Reporting convention:** ROC AUC values are slide-level means **± sample standard deviations across three seeds**. Results from the validation split are **not** independent held-out estimates.

### Primary held-out test — 128 slides

| Architecture | Method | Mean test AUC ± sample SD | Minimum test AUC | Best validation AUC | Mean partial training (mm:ss) |
|---|---|---:|---:|---:|---:|
| CLAM | Standalone | 0.7280 ± 0.0490 | 0.6972 | 0.8366 | 22:48 |
| CLAM | Baseline TIES | 0.7279 ± 0.0566 | 0.6949 | 0.8267 | 22:47 |
| CLAM | Stability-aware | 0.7103 ± 0.0259 | 0.6949 | 0.7884 | 21:51 |
| DSMIL | Standalone | 0.6236 ± 0.0524 | 0.5642 | 0.6193 | 24:04 |
| DSMIL | Baseline TIES | 0.6205 ± 0.0570 | 0.5618 | 0.6264 | 22:49 |
| DSMIL | Stability-aware | 0.6219 ± 0.0571 | 0.5618 | 0.6264 | 22:55 |
| ABMIL | Standalone | 0.6369 ± 0.1767 | 0.4499 | 0.6861 | 18:30 |
| ABMIL | Baseline TIES | 0.6400 ± 0.1720 | 0.4597 | 0.6861 | 18:02 |
| ABMIL | Stability-aware | 0.6398 ± 0.1717 | 0.4597 | 0.6861 | 17:27 |

**Timing definition:** Mean recorded SLURM wall time for **shared candidate generation plus method-specific continuation**, averaged over the three seeds. Candidate-generation time is counted **once**, not once per merged method. These are *partial* workflow times; they exclude queueing, data preparation, offline checkpoint merging, final evaluation, and unrecorded overhead. CLAM/DSMIL timing provenance: [\`final_results/training_job_times.csv\`](final_results/training_job_times.csv), [\`timing_summary.csv\`](final_results/timing_summary.csv), [\`standalone_job_times.csv\`](final_results/standalone_job_times.csv), and [\`PROVENANCE.md\`](final_results/PROVENANCE.md). ABMIL candidate/continuation times were recovered from Pioneer SLURM accounting for candidate jobs **4315985–4315987** and continuation array **4316120**, with method assignment documented by [\`submit_abmil_continuation.slurm\`](submit_abmil_continuation.slurm).

CLAM's lower observed cross-seed SD was largely caused by **a decrease in its best-performing seed**, rather than an improvement in its worst seed. None of the three architectures showed a consistent simultaneous gain in mean held-out AUC and across-seed stability relative to baseline TIES.

Sources: [\`final_results/three_way_summary.csv\`](final_results/three_way_summary.csv), [\`final_results/abmil_three_way_summary.csv\`](final_results/abmil_three_way_summary.csv), and the [consolidated Table 1](paper_tables/table_01_heldout_performance.csv).

### Weighted TIES-style fusion — validation only (54 slides)

| Architecture | Equal weight | AUC weighted | Stability weighted |
|---|---:|---:|---:|
| CLAM | 0.77794 ± 0.04272 | 0.77699 ± 0.04438 | 0.77699 ± 0.04431 |
| DSMIL | 0.57955 ± 0.04618 | 0.58144 ± 0.04546 | 0.57955 ± 0.04687 |
| ABMIL | 0.64820 ± 0.04731 | 0.65199 ± 0.04403 | 0.65530 ± 0.03844 |

ABMIL's stability-weighted result improved mean **validation** AUC by **0.00710** over the equal-weight reference and reduced observed sample SD from **0.04731 to 0.03844**. This was **not evaluated on the held-out test set**.

Sources: [\`final_results/weighted_fusion_validation_summary.csv\`](final_results/weighted_fusion_validation_summary.csv), [\`final_results/weighted_fusion_vs_baseline_validation.csv\`](final_results/weighted_fusion_vs_baseline_validation.csv).

### Cross-architecture ensemble — validation only (54 slides)

| Checkpoint family | CLAM alone | CLAM + ABMIL | CLAM + ABMIL + DSMIL |
|---|---:|---:|---:|
| Standalone | 0.77604 ± 0.05256 | 0.76420 ± 0.06370 | 0.76941 ± 0.05315 |
| Baseline fusion | 0.77794 ± 0.04272 | 0.76136 ± 0.05531 | 0.76847 ± 0.05328 |

In both checkpoint families, CLAM alone had higher mean validation AUC than either equal-probability multi-architecture combination.

Source: [\`experiment_a_outputs/validation_summary.csv\`](experiment_a_outputs/validation_summary.csv).

### Greedy model soup — validation only (54 slides)

Only **CLAM, seed 1** accepted additional candidate checkpoints: AUC increased from **0.79403 to 0.79688** (**+0.00284**) with **three selected candidates**. All other eight architecture/seed runs retained the best single candidate; no improvement was observed. This gain is measured on the same validation set used to select the soup.

Source: [\`final_results/experiment_b_summary.csv\`](final_results/experiment_b_summary.csv).

## Consolidated paper tables

These four CSVs were generated from existing results and cross-checked against published means/SDs by [\`consolidate_paper_tables.py\`](consolidate_paper_tables.py):

| Table | File | Coverage |
|---|---|---|
| 1 | [Held-out performances](paper_tables/table_01_heldout_performance.csv) | All 9 architecture × method groups; three seed AUCs each; **128-slide test** |
| 2 | [Weighted fusions](paper_tables/table_02_weighted_fusions_validation.csv) | Three weighting methods × three architectures; **54-slide validation only** |
| 3 | [Cross-architecture ensembles](paper_tables/table_03_cross_architecture_ensembles_validation.csv) | Two checkpoint families × three ensembles; **54-slide validation only** |
| 4 | [Greedy model soups](paper_tables/table_04_greedy_model_soups_validation.csv) | Best individual versus soup, three architectures/seeds; **54-slide validation only** |

**Do not rerun the table generator in the existing working tree:** it intentionally refuses to overwrite any existing table. Use a separate clean working copy or archive the outputs before regeneration.

## Figures

- [Figure 1: study workflow](paper_figures/exports/figure_01_workflow.png)
- [Figure 2: held-out methods (CLAM, DSMIL, ABMIL)](paper_figures/exports/figure_02_heldout_methods_with_abmil.png) — [PDF](paper_figures/exports/figure_02_heldout_methods_with_abmil.pdf) / [SVG](paper_figures/exports/figure_02_heldout_methods_with_abmil.svg); ABMIL follows its separate continuation protocol.
- [Figure 3: held-out stability/performance trade-off](paper_figures/exports/figure_03_stability_tradeoff.png)
- [Figure 4: held-out seed-paired differences](paper_figures/exports/figure_04_seed_paired_test_changes.png)
- [Figure 5: cross-architecture probability ensembles, validation only](paper_figures/exports/figure_05_experiment_a_ensembles.png)
- [Figure 6: greedy model soups, validation only](paper_figures/exports/figure_06_experiment_b_greedy_soups.png)
- [Figure 7: weighted-fusion validation comparison](paper_figures/exports/figure_07_weighted_fusion_validation.png)

The original six-figure index in [\`paper_figures/README.md\`](paper_figures/README.md) and [\`PAPER_FIGURES.md\`](PAPER_FIGURES.md) is a **historical snapshot**; this root README links the newer ABMIL-inclusive Figure 2 and added weighted-fusion Figure 7. Figure labels in the final PDF report may be ordered differently from these repository asset names. Captions and generation scripts are in [\`paper_figures/\`](paper_figures/).

![Held-out performance across three MIL architectures](paper_figures/exports/figure_02_heldout_methods_with_abmil.png)

*Held-out test ROC AUC means ± sample SD across three seeds, with the separate ABMIL protocol noted.*

## Code and repository structure

| Location | Purpose |
|---|---|
| [\`feature_extract.py\`](feature_extract.py), [\`con_H5-cv.py\`](con_H5-cv.py), [\`Dataset_verify.py\`](Dataset_verify.py) | Original feature download, conversion, and slide/split verification |
| [\`train_candidates_clam.py\`](train_candidates_clam.py), [\`train_candidates_dsmil.py\`](train_candidates_dsmil.py), [\`test_candidates_abmil.slurm\`](test_candidates_abmil.slurm) | Generate candidate checkpoints and early validation histories |
| [\`train_repro_clam.py\`](train_repro_clam.py), [\`train_repro_dsmil.py\`](train_repro_dsmil.py), [\`train_stability_clam.py\`](train_stability_clam.py), [\`train_stability_dsmil.py\`](train_stability_dsmil.py) | Original CLAM/DSMIL baseline and stability-oriented model selection |
| [\`train_fusion_clam.py\`](train_fusion_clam.py), [\`train_fusion_dsmil.py\`](train_fusion_dsmil.py), [\`standalone_comparison.py\`](standalone_comparison.py) | Continuation training and matched standalone comparison |
| [\`prepare_abmil_fusions.py\`](prepare_abmil_fusions.py), [\`submit_abmil_continuation.slurm\`](submit_abmil_continuation.slurm), [\`evaluate_abmil_heldout.py\`](evaluate_abmil_heldout.py) | Separate ABMIL three-method continuation and held-out evaluation |
| [\`prepare_abmil_weighted_fusions.py\`](prepare_abmil_weighted_fusions.py), [\`prepare_other_weighted_fusions.py\`](prepare_other_weighted_fusions.py), [\`train_abmil_weighted_fusions.slurm\`](train_abmil_weighted_fusions.slurm) | Controlled weighted TIES fusion experiments |
| [\`experiment_a_ensemble.py\`](experiment_a_ensemble.py), [\`experiment_b_greedy_soup.py\`](experiment_b_greedy_soup.py) | Validation-only alternative fusion experiments |
| [\`heldout_evaluation/\`](heldout_evaluation/) | Per-run held-out test AUCs and ABMIL prediction scores |
| [\`experiment_a_outputs/\`](experiment_a_outputs/), [\`experiment_b_outputs/\`](experiment_b_outputs/) | Validation result tables, manifests, and traces (no model weights) |
| [\`final_results/\`](final_results/), [\`paper_tables/\`](paper_tables/), [\`paper_figures/\`](paper_figures/) | Summaries, timing records, consolidated tables, and figures |
| [\`report/Project2_Manuscript_Draft.md\`](report/Project2_Manuscript_Draft.md) | Archived draft; **not necessarily the latest submitted PDF** |

## Reproducibility and verification

Experiments ran using Python/PyTorch on the **Case Western Reserve University Pioneer GPU/SLURM system**. Existing wrappers load **Python/3.11.3-GCCcore-12.3.0** and activate the project-specific virtual environment. Paths and environment configuration are HPC-specific, and a fully pinned dependency lockfile is not supplied.

**Files not published to GitHub:** downloaded slide-feature data/split CSVs, most model checkpoints, original training histories, and full HPC runtime environment. Reproducing training requires downloading/preparing the dataset, restoring the split definitions, adjusting paths, and retraining or restoring checkpoint artifacts. The repository does **not** offer a single complete, turnkey rerun command.

**Existing result verification (CPU, without new model training):**

\`\`\`bash
python3 verify_published_results.py
python3 verify_project2_additions.py
python3 verify_three_way.py
\`\`\`

These commands verify committed consistency for the original CLAM/DSMIL records. ABMIL's held-out predictions were separately checked against reported AUCs using [\`verify_and_summarize_abmil.py\`](verify_and_summarize_abmil.py) on Pioneer; that script creates its summary and refuses to overwrite an existing summary. The four paper-table CSVs were generated using [\`consolidate_paper_tables.py\`](consolidate_paper_tables.py), which also refuses to overwrite existing outputs.

**Historical experiment submission scripts** include \`test_candidates.slurm\`, \`test_stability.slurm\`, \`reproducibility_fusion.slurm\`, \`submit_abmil_continuation.slurm\`, \`experiment_a_predict.slurm\`, \`experiment_b_greedy_soup.slurm\`, and the weighted-fusion SLURM wrappers. They reference existing archived checkpoints, assume the Pioneer directory layout, and often prevent overwriting outputs. **Do not resubmit completed jobs blindly.** For code-submission packaging, inspect [\`package_project2_code.sh\`](package_project2_code.sh) and the [course completion checklist](PROJECT2_COMPLETION.md).

## Limitations

1. **Three seeds, one dataset:** reported standard deviations are descriptive, not confidence intervals or proof of statistical significance.
2. **Validation-only exploratory extensions:** weighted TIES, heterogeneous ensembles, and model soups were all evaluated on the same 54-slide set used in model/checkpoint selection; observed gains may be optimistic.
3. **Test-set history:** test performance had been examined in previous phases, limiting a claim of fully untouched prospective evaluation.
4. **Separate ABMIL protocol:** the newer ABMIL comparison does not exactly match the CLAM/DSMIL continuation/training configuration.
5. **Checkpoint versus seed variability:** the stability penalty uses within-candidate checkpoint-level variation; reduced variability **across independent seeds** must be established separately.
6. **Reduced CLAM variance came with lower peak AUC**, not improvement of its worst seed, so it is not a stand-alone reliability win.
7. **Incomplete split and environment auditing:** slide-file disjointness was checked, not patient-level independence. Checkpoint diversity, exact environment reproducibility, and full wall-clock/GPU-hour cost were not established.
8. **Code/data availability:** trained weights and feature data are largely absent from GitHub; reproducibility from scratch requires external dataset files and environment setup.

## Attribution and references

**Original reproduction — Donthula Karthikraj:** baseline ABMIL/CLAM/DSMIL workflows; downloaded pre-extracted features; organized slide bags, verified splits, ran original HPC experiments, and supplied initial code, checkpoints, and logs.

**Extensions — Aydin Gurudutt:** stability-aware candidate selection and merging across seeds; standalone and held-out comparisons; ABMIL continuation evaluation; weighted fusion, probability ensembling, greedy model soups; analysis, visualization, and consolidated paper tables.

**Original project:** [karthikraj2103/Final-project-CSDS463](https://github.com/karthikraj2103/Final-project-CSDS463)  
**Current extended implementation:** [swimstingray/Final-project-CSDS463](https://github.com/swimstingray/Final-project-CSDS463)  
**Underlying research code:** [mammadov7/mil_merging](https://github.com/mammadov7/mil_merging)  
**Research paper:** Mammadov et al., *Reducing Variability of Multiple Instance Learning Methods for Digital Pathology*, MICCAI 2025  
**Merging method:** Yadav et al., *TIES-Merging: Resolving Interference When Merging Models*, NeurIPS 2023  
**Model soups:** Wortsman et al., *Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy Without Increasing Inference Time*, ICML 2022

The final project examines trade-offs between mean discrimination performance, variability across runs, and additional fusion complexity; it does not claim a generally improved clinical classifier.
