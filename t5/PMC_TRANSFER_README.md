# T5: PMC candidate training followed by MEDEC

Open `t5_pmc_then_medec_detection.ipynb` with the existing **Python (Transformers)** kernel. Keep `pmc_transfer_data.py` alongside it. The paired dataset is absent from this checkout. Set `T5_PMC_PAIRED_DIR` to the original batch directory containing `manifest.json`, `candidate_pairs.jsonl`, and `candidate_annotations.jsonl`. The default location is `PMC edits 2000/` at the repository root. The original `t5_error_detection_baseline.ipynb` is unchanged.

## Training schedule

| Setting | PMC stage | MEDEC stage |
|---|---|---|
| Starting weights | Pretrained `google-t5/t5-base` | Weights learned during PMC stage |
| Training records | 4,000: both variants of all 2,000 cases | Official 2,189 training notes |
| Epochs | 1 fixed epoch | 6 epochs, as in the baseline |
| Initial learning rate | 5e-5 | 5e-5 with a fresh optimizer/scheduler |
| Schedule | Linear decay; no warmup | Linear decay; no warmup |
| Microbatch / accumulation | 1 / 4 | 4 / 1 |
| Input length | Up to 1,536 tokens; no truncation allowed | 512 tokens, matching baseline |
| Dropout / weight decay | 0.1 / 0.01 | 0.1 / 0.01 |
| Selection | End of the fixed epoch | Best validation macro F1, checked every 100 updates |

Both stages use the baseline detection prompt, `yes`/`no` output tokens, first-decoder-position scoring, and a 0.5 decision threshold. This experiment trains **detection only**. It does not train sentence localization or correction generation.

The PMC stage uses provisional labels as explicitly requested. It records this choice without changing source approvals. All pairs train together; there is no artificial split between a clean record and its edited counterpart. Stage 1's fixed epoch is not selected using MEDEC validation. The same official validation set is measured before PMC, after PMC, and after MEDEC to make transfer visible.

## Run

1. For a short pipeline check, set `SMOKE_TEST=True` in setup and run all cells. This selects two complete PMC pairs and eight examples per MEDEC training/validation subset, with two optimizer updates per stage. Full-batch structural, overlap and PMC token-length audits still run.
2. Restart the kernel, set `SMOKE_TEST=False`, and run all cells for the full experiment. Start from fresh pretrained weights, not the previous smoke or overfit model.
3. Keep `RUN_TEST_EVALUATION=False` during development. When the experiment design is fixed, enable it in setup for the final test evaluation. No later cell overrides this setting.

Smoke mode writes diagnostics but does not save large model checkpoints by default and does not exercise best-checkpoint restoration. Smoke metrics are not performance estimates. Full mode saves the PMC stage model, MEDEC checkpoints, selected final model, and phase-specific histories under `t5/t5-pmc-then-medec/<timestamp>/`.

## Data checks

- Verify batch hashes, exactly 2,000 pairs / 4,000 records, article grouping, labels, and one-sentence changes.
- Screen both PMC variants against all official MEDEC splits using text/IDs only. Exact normalized matches or high five-word-shingle overlap stop training. This is a heuristic, not proof of absence of semantic overlap.
- Audit all PMC inputs with the actual T5 tokenizer. Fail rather than silently truncate any PMC input. The 1,536-token limit is specific to stage 1; no label-based cropping is performed.
- Preserve the baseline MEDEC truncation audit and preprocessing so comparisons remain interpretable. Test examples are not dropped.
- Verify that the model object and a weight probe pass unchanged between stages, while a new MEDEC Trainer starts without an optimizer or scheduler.

Only clinical text enters the model. Source IDs, variants, location labels, edit explanations and paired clean text are not supplied as features. The batch is diagnosis-only and oncology-heavy, so gains on synthetic training records do not establish gains across MEDEC categories.

## Outputs and reproducibility

`phase_validation_metrics.csv` compares the three phases. `pmc_data_audit.json`, `pmc_token_length_audit.json`, and `pmc_overlap_hits.json` record data checks. `run_metadata.json` records hyperparameters, package versions, baseline notebook hash, PMC hashes, MEDEC split hashes/fingerprints, and checkpoint selection. Separate histories distinguish synthetic fitting from MEDEC generalization.

For offline execution, set `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` when model/tokenizer files are cached. Optionally set `MEDEC_LOCAL_DIR` to a directory containing the official cached `medec-ms-train.arrow`, `medec-ms-validation.arrow`, and `medec-ms-test.arrow` files. Counts and content hashes are still recorded. `T5_PMC_SMOKE_TEST=1` enables smoke mode without editing the notebook.

The one-epoch PMC schedule is an initial experimental choice, not an optimized setting. Compare final MEDEC validation performance against the original MEDEC-only baseline before deciding whether the extra training helps.
