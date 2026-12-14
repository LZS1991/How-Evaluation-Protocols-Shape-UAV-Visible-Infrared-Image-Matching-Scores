# How Evaluation Protocols Shape UAV Visible-Infrared Image-Matching Scores

This is the official repository for the scoring code and the table-generation  
scripts used in the evaluation audit. The repository re-scores stored predictions  
under controlled protocol changes and writes LaTeX and CSV tables. No matcher is  
trained, fine-tuned or re-run here, and no imagery or model weights are  
redistributed.

## News

[2026.12.14] Scoring code and table-generation scripts released.

## Introduction

Visible-infrared image-matching scores depend on the matcher and on the  
evaluation protocol used to measure it. This repository accompanies an audit  
that re-scores stored predictions under controlled changes to reference  
construction, retained-match count, assignment rule, and geometric endpoint,  
keeping pair-level failure states attached throughout. The study shows that  
reference provenance shifts method rankings more than an annotator change, that  
a frozen-weight adaptation leads at its reported operating point but falls  
behind at 200 matches, and that a prediction-only consistency proxy can rise  
while the reference-based error barely changes. The code implements pair-macro  
transfer success, nearest-neighbour and injective assignment, registration  
endpoints, bootstrap intervals, and a ten-block held-out selection analysis. It  
reuses archived dumps and annotation records rather than training or re-running  
matchers, and writes LaTeX and CSV tables directly from stored results. The  
accompanying guidance states what a matching score should report: reference  
provenance, assignment rule and denominator, cardinality curve, selection and  
deployment counts, and geometric endpoints with their failure records.

## Requirements

- Python 3.8.20
- NumPy 1.24.4
- SciPy 1.10.1
- OpenCV 4.4.0
- Pillow 9.5.0
- PyTorch 1.9.1 with CUDA 11.1
- One NVIDIA GPU with 24 GB memory (not required for offline reductions)

## Installation

```bash
python -m pip install -r requirements.txt
```

Install a PyTorch build that matches the CUDA device and driver, or a CPU build  
if only the offline reductions are re-run.

## Getting Started

### Path configuration

Data and results are not redistributed. All scripts resolve input and output  
locations through `_paths.py` at the repository root. The root is inferred from  
the location of that file, so the repository can be cloned anywhere without  
editing source code. Point the following environment variables at local copies:

| Variable             | Meaning                                                   | Default when unset          |
| -------------------- | --------------------------------------------------------- | --------------------------- |
| `BENCH_ROOT`         | Project root; set only if the local layout differs        | this repository root        |
| `BENCH_DATA_ROOT`    | Directory with source data and generated pair lists       | `<BENCH_ROOT>/data`         |
| `BENCH_RESULTS_ROOT` | Directory with prediction dumps and derived result files  | `<BENCH_ROOT>/results`      |
| `BENCH_MANUAL_ROOT`  | Directory with manual annotations and B1 annotation packs | `<BENCH_ROOT>/manual_tasks` |
| `BENCH_JAVA_BIN`     | Java bin directory; only needed by annotation helpers     | system `PATH`               |

The legacy `MVMMUAV_*` variable names remain accepted as fallbacks.

Copy `paths.example.env` to `.env`, replace each `/path/to/...` placeholder with  
a real directory, and export the values in the shell. The scripts do not read  
`.env` directly, so export is required.

```bash
cp paths.example.env .env
export BENCH_ROOT=/absolute/path/to/this/repository
export BENCH_DATA_ROOT=/absolute/path/to/your/data
export BENCH_RESULTS_ROOT=/absolute/path/to/your/results
export BENCH_MANUAL_ROOT=/absolute/path/to/your/manual_tasks
```

PowerShell:

```powershell
Copy-Item paths.example.env .env
$env:BENCH_ROOT = "C:\absolute\path\to\this\repository"
$env:BENCH_DATA_ROOT = "C:\absolute\path\to\your\data"
$env:BENCH_RESULTS_ROOT = "C:\absolute\path\to\your\results"
$env:BENCH_MANUAL_ROOT = "C:\absolute\path\to\your\manual_tasks"
```

Use absolute paths. Relative values are resolved against the current working  
directory by the shell, which makes results machine dependent.

### Data preparation

Only the inputs used by a given script need to exist. Missing inputs raise a  
file error rather than producing a substituted value. Create the output  
directory `<BENCH_ROOT>/draft/` before running the table generators.

```
<BENCH_MANUAL_ROOT>/
  gt_annotation/gt_correspondences_dronevehicle.json
  annotation_suite/b1/out/proposal_40/proposal_pack.json
  annotation_suite/b1/out/A1/results.json
  annotation_suite/b1/out/A2/results.json
<BENCH_RESULTS_ROOT>/
  dump_dronevehicle_*.json
  beta_pp_*.json
  pairs_b1_120_manifest.json
  c1_topk_budget.json
  routeA_v3/per_pair.csv
<BENCH_ROOT>/draft/
  output LaTeX fragments are written here
```

`routeA_v3/per_pair.csv` is produced by `export_routeA_per_pair.py` from the  
stored dumps and the reviewed reference. Generate it before running the table  
generators that read it.

### Scoring

Commands are run from the repository root. Each script locates `_paths.py` from  
its own file location and also works from another working directory.

```bash
# Per-pair scores and geometric endpoints
python matching/export_routeA_per_pair.py
python matching/eval_geometric_gt.py
python matching/run_geometric_benchmark.py
python matching/eval_one_to_one_matching.py
python matching/eval_registration_success.py
python matching/eval_fit_vs_identity.py

# Reference provenance and cardinality
python matching/eval_b1_reference_policy.py
python matching/eval_b1_proposal_vs_free.py
python matching/eval_b1_selection_agreement.py
python matching/eval_rho_ci_35.py
python matching/eval_c1c2_budget_failure.py
python matching/eval_routeA_v2_sensitivity.py
python matching/eval_inclusion_check.py

# Statistics, consistency and held-out selection
python matching/eval_c3_per_baseline_stats.py
python matching/eval_routeA_v2_main_ci.py
python matching/eval_proxy_strict.py
python matching/eval_cluster_and_decomp.py
python matching/eval_failure_accounting.py
python matching/eval_oos_selection.py
python matching/eval_selection_consequence.py
```

### Table generation

```bash
python matching/gen_routeA_t7.py
python matching/gen_routeA_supp_s3.py
python matching/gen_supp_s1_5.py
python matching/build_routeA_v2_tables.py
```

Each script prints its output paths. The scripts `gen_routeA_t7.py` and  
`gen_routeA_supp_s3.py` read data at module load, so they require  
`routeA_v3/per_pair.csv` before they can be imported. Bootstraps and seeded  
resampling use the fixed seeds recorded in the scripts. Re-running a script  
overwrites its own outputs.

## Repository layout

```
_paths.py                           central, configurable path resolution
matching/                           scoring scripts and table generators
paths.example.env                   template for local path configuration
requirements.txt                    tested dependency versions
```

The scoring scripts cover the geometric ground-truth pipeline, per-pair result  
export, reference-policy and inclusion checks, fixed-budget and cardinality  
scoring, injective assignment, paired intervals and significance tests,  
registration endpoints, the consistency proxy, held-out selection and annotator  
agreement. Two small helpers, `agreement_lib.py` and `reciprocal_inlier.py`,  
keep the scoring code independent of the annotation tool package and of  
model-building code. Synthetic-warp and natural-cross-frame results are  
reductions of stored artifacts; the scripts that generated those artifacts are  
outside this release.

## Results

The table generators write the following outputs. No number is retyped by hand.

| Output                                  | Generator                       | Destination                                                                                      |
| --------------------------------------- | ------------------------------- | ------------------------------------------------------------------------------------------------ |
| Transfer success at six retained counts | `gen_routeA_t7.py`              | `<BENCH_ROOT>/draft/_routeA_v2_t7.tex`                                                           |
| Supplementary S3 tables                 | `gen_routeA_supp_s3.py`         | `<BENCH_ROOT>/draft/_supp_routeA_v2_s3_1.tex`, `_s3_2.tex`                                       |
| Three-reference comparison              | `gen_supp_s1_5.py`              | `<BENCH_RESULTS_ROOT>/routeA_v3/table_s1_5.csv` and a LaTeX fragment                             |
| Cardinality and inclusion extracts      | `build_routeA_v2_tables.py`     | `<BENCH_ROOT>/draft/` LaTeX fragments and `<BENCH_RESULTS_ROOT>/routeA_v2_review/` JSON extracts |
| Held-out selection table                | `eval_selection_consequence.py` | `<BENCH_ROOT>/draft/_routeA_v2_t7b.tex`                                                          |

## Citation

If this code is useful in your research, please cite the associated paper.

```bibtex
@article{****,
  title={How Evaluation Protocols Shape UAV Visible-Infrared Image-Matching Scores},
  author={Wanjie Lu, Chaoyang Niu, Yuanli Li},
  affiliation={****},
  journal={****},
  year={2026},
  volume={****},
  number={****},
  pages={****}
}
```
