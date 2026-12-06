# Repository remediation log — items 3–8

Date: 06/12/2026

## Completed in this revision

1. **Presentation/report consistency:** Removed `[TBD]` and `[Chèn ...]` placeholders from the demo slides and final report. E5 is populated only with metrics available in `m5_val_benchmark.json`; E6 distinguishes M5-only CPU inference from end-to-end latency that has not been measured. Added charts derived from the committed JSON.
2. **Experiment reproducibility scaffolding:** Added `scripts/evaluate_experiments.py` for aggregating real prediction/latency CSVs for E1, E2, E3, E4 and E6; documented schema, threshold selection and run instructions in `docs/experiments/EXPERIMENT_RUNBOOK.md`. Added unit tests for the aggregator. The script does not run inference or invent records.
3. **Data placement:** Added `docs/data/DATA_SETUP.md`, clarified that 800 metadata rows are present but their referenced RTFS videos and user-collected test media are absent from this ZIP, and tightened `.gitignore` for local test/raw media.
4. **Subset/crop scripts:** Documented the actual two-step flow (`prepare_rtfs_metadata.py` then `extract_rtfs_crops.py`). No redundant `make_subset_local.py` was added.
5. **M5 model state:** Documented that the fine-tuned adapter is optional and absent from this repository snapshot. Corrected stale comments that attributed fine-tuned test metrics to a checkpoint not included here. Aligned the default Deepfake threshold with the committed pretrained model's validation-selected threshold (0.5935); this remains validation-calibrated, not an independent test threshold.
6. **Repository structure:** Added README files to `src/utils/` and `project_management/` explaining their intended roles without inventing project artifacts.
7. **Readiness and test evidence:** Added `scripts/audit_repo_readiness.py` and fresh `results/repo_readiness_audit.json`; all six core module entry points and app syntax pass static audit. Archived the obsolete audit JSON as `m5_e2e_demo_verification_legacy.json`. Updated the test report with the current run: 77 passed, 1 failed because `streamlit` is not installed in this execution environment. UI-09 remains unexecuted.

## Still requiring real-world execution/data

- E1–E4 require actual Anti-Spoof validation/test predictions and user-collected data.
- E6 end-to-end requires measured latency for image, video and webcam modes with the full pipeline.
- A fresh independent M5 `test` benchmark requires the local RTFS video files and model dependencies.
- UI-09 requires a manual browser/webcam permission-denial test.
- The fine-tuned M5 adapter must be supplied by the team if the report is to claim results from that checkpoint.

No missing experimental values were fabricated in this revision.
