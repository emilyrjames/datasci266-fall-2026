# Detecting and Localizing Errors in Clinical Notes with Language Models

Brooke Jacobs and Emily James · DATASCI 266 · Fall 2026

This project evaluates a two-stage pipeline on MEDEC-MS. It first predicts whether a clinical note contains an error, then identifies the erroneous sentence in flagged notes. We compare T5-base, SciFive-base, and Qwen3-8B, test T5 transfer training on PMC-Patients examples with synthetic errors, and compare Qwen detection with no retrieval, PMC-Patients retrieval, and MedQA retrieval.

On the 597-note test set, Qwen3-8B reached 71.02% detection accuracy with MedQA retrieval, 58.39% without retrieval, and 56.95% with PMC-Patients retrieval. The corpus audit found possible overlap between MedQA and the evaluation notes, including retrieved questions that revealed the benchmark answer. T5 transfer training gave nearly the same error-class F1 as MEDEC-MS-only training (0.5775 and 0.5776, respectively).

T5-base and SciFive-base localized errors with 96.5% and 97.7% accuracy when given notes already known to contain an error, and 95.0% on errors outside the final sentence, where an always-last-sentence baseline scores zero. A twin-note comparison suggests the erroneous content, not sentence position alone, drives most of that accuracy. Paired with Qwen3-8B MedQA-retrieval detection, the end-to-end pipeline reached 70.5% official accuracy (about 50% with the fine-tuned T5 detector). Detecting errors was the main bottleneck.

## Experiment notebooks

| Model | Condition | Notebooks |
| --- | --- | --- |
| T5 | MEDEC baseline and overfit check | [Baseline](t5/t5_error_detection_baseline.ipynb), [overfit check](t5/t5_overfit_256_check.ipynb) |
| T5 | PMC transfer training | [Paired](t5/t5_pmc_then_medec_detection.ipynb), [unpaired](t5/t5_pmc_unpaired_then_medec_detection.ipynb) |
| Qwen | No retrieval | [MEDEC-MS validation](qwen/no-retrieval/ms_qwen_detection_no_retrieval_medec_ms_validation.ipynb), [MEDEC-MS test](qwen/no-retrieval/ms_qwen_detection_no_retrieval_medec_ms_test.ipynb) |
| Qwen | PMC retrieval | [Detection on MEDEC-MS test](qwen/pmc-retrieval/ms_pmc_qwen_detection_retrieval_medec_ms_test.ipynb), [compiled detection](qwen/pmc-retrieval/ms_pmc_detection.ipynb), [correction](qwen/pmc-retrieval/ms_pmc_correction.ipynb) |
| Qwen | Screened MedQA retrieval | [MEDEC-MS validation with retrieval ablations](qwen/medqa-retrieval/screened/ms_medqa_qwen_detection_drop_leakage.ipynb) |
| Qwen | Unscreened MedQA retrieval | [MEDEC-MS validation](qwen/medqa-retrieval/unscreened/ms_medqa_qwen_detection_keep_leakage.ipynb), [MEDEC-MS test](qwen/medqa-retrieval/unscreened/ms_medqa_qwen_detection_medec_ms_test.ipynb), [PMC validation](qwen/medqa-retrieval/unscreened/ms_medqa_qwen_detection_keep_leakage_pmc_validation.ipynb) |
| T5, SciFive | Subtask A (detection), Subtask B (localization), end-to-end pipeline with Qwen MedQA detection | [Localization and pipeline](localization%20and%20pipeline/MEDEC_experiments_and_pipeline.ipynb) |
| T5 | Earlier single-model attempt at detection and localization (one model outputs -1 or the sentence ID) | [Early experiments](localization%20and%20pipeline/earlier_attempts/Early_experiments_T5.ipynb) |

Start Qwen kernels inside the repository. The notebooks locate the [shared pipeline](DSPy/README.md), which contains the CLI, tests, evaluation inputs, and artifacts. Use the existing Qwen kernel or install the [notebook requirements](DSPy/requirements-notebook.txt) in your Python environment. The unscreened MedQA condition can retrieve source cases overlapping with MEDEC-MS.

The T5 transfer notebooks require external copies of the original PMC batches. See the [paired](t5/PMC_TRANSFER_README.md) and [unpaired](t5/PMC_UNPAIRED_README.md) input requirements. The [unscreened MedQA PMC validation notebook](qwen/medqa-retrieval/unscreened/ms_medqa_qwen_detection_keep_leakage_pmc_validation.ipynb) requires the original 500-record sample via `PMC_VALIDATION_FILE`. Saved results are available below. Place the raw PMC-Patients download at `data/PMC-Patients.csv` for PMC retrieval.

The localization notebook can reload saved predictions (`medec_experiments.pkl`) instead of retraining, and its pipeline section reads the Qwen MedQA detection predictions (`medqa_pairs_predictions - medqa_pairs_predictions.csv`). Both are in the `localization and pipeline` folder. Upload them to Colab and update the pickle path in the load cell.

### Saved artifacts

- [T5 notebook metrics](t5/artifacts/README.md)
- [Qwen without retrieval](qwen/no-retrieval/artifacts/README.md)
- [Qwen with PMC retrieval](qwen/pmc-retrieval/artifacts/README.md)
- [Qwen with screened MedQA](qwen/medqa-retrieval/screened/artifacts/README.md)
- [Qwen with unscreened MedQA](qwen/medqa-retrieval/unscreened/artifacts/README.md)
- [Localization predictions](localization%20and%20pipeline/medec_experiments.pkl)
- [Best Subtask A output (Qwen MedQA detection)](localization%20and%20pipeline/medqa_pairs_predictions%20-%20medqa_pairs_predictions.csv)
