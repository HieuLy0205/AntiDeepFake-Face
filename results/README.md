# Results index

| Artifact | Scope | Interpretation |
|---|---|---|
| `m5_val_benchmark.json` | Four M5 candidate models, 240 validation videos, 5 frames/video | Current E5 validation benchmark |
| `m5_val_predictions.csv` | Per-video predictions for the four models on the validation split | Source predictions for E5 analysis |
| `e5_val_roc_auc_comparison.png` | Chart derived from `m5_val_benchmark.json` | Validation ROC-AUC comparison |
| `m5_cpu_batch1_fps.png` | Chart derived from `cpu_latency` in the same benchmark | M5 model inference only, not full pipeline |
| `repo_readiness_audit.json` | Static module import and app syntax audit | Does not load models or run inference |
| `m5_e2e_demo_verification_legacy.json` | Earlier diagnostic output | Historical artifact; not current readiness evidence |

E1–E4 and E6 end-to-end outputs are not present in this repository snapshot. Do not interpret
unit tests, static audits, model-only CPU latency or validation metrics as substitutes for those
experiments. See `docs/experiments/EXPERIMENT_RUNBOOK.md`.
