# Unpaired PMC → MEDEC T5 experiment

Open `t5_pmc_unpaired_then_medec_detection.ipynb` using the existing **Python (Transformers)** kernel, from the project or t5 directory.

The notebook follows `t5_pmc_then_medec_detection.ipynb` while replacing the paired PMC input with `PMC unpaired 4000/candidate_unpaired.jsonl`. It keeps all 2,000 existing errors exactly and adds 2,000 unrelated presumed-clean cases from different articles. Both classes remain provisional, as explicitly requested for the experiment.

## Unchanged training configuration

- Fresh `google-t5/t5-base`, original yes/no detection prompt, first-token scoring, threshold 0.5.
- PMC: all 4,000 records, one fixed epoch, learning rate 5e-5, microbatch 1 / accumulation 4, maximum 1,536 tokens with no truncation.
- MEDEC: official 2,189 training examples, six epochs, learning rate 5e-5, batch size 4, 512-token limit, best checkpoint selected by validation macro F1 every 100 steps.
- Carry PMC-trained weights into MEDEC while resetting the optimizer and scheduler.
- Dropout 0.1, weight decay 0.01, linear learning-rate decay, seed 42.

The new PMC training monitor is a fixed random balanced sample of 32 examples per class. It is not validation data. The full official MEDEC validation set is measured before PMC, after PMC, and after MEDEC as before.

## Run

Set `SMOKE_TEST=True` for a short two-update-per-stage check, then restart the kernel and set it to `False` for full training. The notebook defaults to the full configuration. Smoke mode still audits all 4,000 records and their MEDEC overlap but trains on only two examples per class. It does not save model weights or exercise best-checkpoint restoration.

Keep `RUN_TEST_EVALUATION=False` while comparing designs. Enable it in setup only for final test evaluation; the new notebook does not force it on in the test cell. The existing notebook is not modified.

New output directory: `t5/t5-pmc-unpaired-then-medec/<timestamp>/`. The phase comparison is saved as `phase_validation_metrics.csv`. Audits and run metadata record the new dataset hashes and the source paired-notebook hash.

Keep `pmc_transfer_data.py` and `pmc_unpaired_data.py` beside the notebook. Both PMC datasets are absent from this checkout. Set `T5_PMC_UNPAIRED_DIR` to the original unpaired directory containing `manifest.json` and `candidate_unpaired.jsonl`, and `T5_PMC_PAIRED_DIR` to the original paired directory containing `candidate_pairs.jsonl`. The defaults are `PMC unpaired 4000/` and `PMC edits 2000/` at the repository root. The original paired batch is used only to verify unchanged error records and source disjointness; its clean records do not enter training. Offline options remain the same as in the paired notebook.

This remains a binary detection experiment; it does not train localization or correction generation. Paired training examples alone do not constitute evaluation leakage, and random new controls introduce potential topic differences. Compare validation macro F1 and class-specific recall/specificity without assuming an improvement in advance.

## Verification performed

The complete new notebook passed an end-to-end smoke run with the cached pretrained T5-base model on 2026-11-01. Both training stages, weight handoff, metrics and provenance saving completed; test evaluation stayed off. All 2,000 error objects match the prior batch exactly, and every new control matches its sampled source text. The resulting 4,000 records have 4,000 distinct article IDs, no detected exact/high lexical overlap with MEDEC, and a maximum prompted length of 1,368 tokens. Full training has not been run for this new experiment.
