# MS error correction with independent PMC retrieval

Runnable adaptation of [WangLab at MEDIQA-CORR 2024, §4.2](https://arxiv.org/pdf/2404.14544). It uses the project's local **PMC-Patients** corpus instead of MedQA. Start with [the correction notebook](../qwen/pmc-retrieval/ms_pmc_correction.ipynb) or the commands below. No model performance results are claimed: a model provider and credentials are required to run generation and prompt optimization.

## Experiment design

| Component | Paper's MS method | This implementation |
|---|---|---|
| Retrieval | TF-IDF over MedQA questions, with answer choices and correct answer | TF-IDF over original PMC patient summaries; 180-word windows with stride 140; top 3 passages from distinct PMIDs |
| Correction input | Error line, extracted answer, correct MedQA answer | Error sentence, extracted clinical claim, replacement claim inferred from note and PMC evidence |
| Correction stages | DSPy chain of thought and optimized examples | Three DSPy chain-of-thought modules: extract claim, resolve claim, minimally rewrite sentence |
| Optimization | BootstrapFewShotWithRandomSearch, 20 examples, ROUGE-L | Same optimizer and ROUGE-L objective; up to 20 demonstrations per predictor; default 8 candidate programs (an implementation choice, separate from demo count) |
| Main evaluation | End-to-end shared task | **Oracle correction**: gold erroneous sentence supplied, errors only |
| Optional full pipeline | Extract/compare answer, locate line, correct | Compile an evidence-conditioned detector using accuracy; locate with uncompiled DSPy Predict; then correct |
| Language model | GPT-4-0125-preview, temperature 1, top_p 1, max tokens 4096 | Explicit provider/model required; same generation settings by default, configurable for model compatibility |

The independent corpus fundamentally changes the task: a similar PMC case is **not an answer key**. Prompts require the model to consider patient-specific context and avoid transferring another patient's diagnosis or treatment just because it was retrieved. This is an adaptation, not an exact reproduction or a claim of equivalent performance. DSPy optimizes prompts/examples, not model weights.

The correction optimizer bootstraps all three correction stages against the final sentence's ROUGE-L. A trace is accepted at ROUGE-L ≥0.7; candidate selection uses continuous ROUGE-L. This trace-acceptance threshold is an implementation choice, **not** the paper's UW output-rejection heuristic. There is no UW-style correction fallback here.

## Setup and pilot

Run from this folder in a Python environment (core pipeline validated with Python 3.14). The optional semantic scorer may need a separate Python 3.11 environment compatible with TensorFlow/PyTorch.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v

# Small retrieval pilot, no language-model calls.
python run.py prepare --max-patients 500 --out artifacts/pilot-data
```

The default PMC path is `../data/PMC-Patients.csv`. It uses the original patient summaries, not synthetic error edits. Preparation downloads `mkieffer/MEDEC-MS`, validates all three splits, screens PMC against **input texts only**, and saves split files, the index, overlap audit and manifests. It does inspect test label structure for schema integrity but never uses test labels in retrieval, compilation or model selection. Existing output folders are refused to prevent accidental overwrites; use a fresh folder after a failed preparation, optionally reusing its downloads with `--cache-dir path/to/hf-cache`.

Configure your provider's credentials through environment variables. Set `MS_LM_MODEL` to an available DSPy `provider/model` identifier; optionally set `MS_LM_API_BASE` for a compatible endpoint. Do not commit credentials. No model is silently chosen in place of the paper's model. Model calls transmit the selected MS note, retrieved public PMC passages and prompt demonstrations to that provider.

```bash
# After setting MS_LM_MODEL and your provider's credentials:
python run.py evaluate --data artifacts/pilot-data --mode oracle \
  --limit 5 --out artifacts/zero-shot-pilot

python run.py compile --data artifacts/pilot-data \
  --train-limit 20 --val-limit 10 --demos 20 --candidates 2 \
  --out artifacts/compiled-pilot

python run.py evaluate --data artifacts/pilot-data --mode oracle \
  --compiled artifacts/compiled-pilot --limit 20 \
  --out artifacts/compiled-validation-pilot
```

Compilation makes repeated paid calls if the configured provider charges for usage. Start with the pilot. DSPy's optimizer also evaluates baseline candidate programs in addition to `--candidates`; that argument is not a request budget. Every attempted correction uses three module calls, plus detection/localization for the full pipeline. Prompt caching can reduce repeated calls. Small training sets may yield fewer than 20 usable demonstrations.

## Full experiment and ablation

Use a new preparation directory **without `--max-patients`** for all local PMC patients. Full indexing can require several GB of memory and substantial CPU time; retrieval uses up to 150,000 TF-IDF features. Freeze the overlap threshold (default 0.85), corpus, model, retrieval count and optimizer settings before evaluating test.

```bash
python run.py prepare --out artifacts/full-data
python run.py compile --data artifacts/full-data --with-detector \
  --out artifacts/compiled-full

# Development evaluation (validation also selected demonstrations).
python run.py evaluate --data artifacts/full-data \
  --compiled artifacts/compiled-full --mode oracle \
  --out artifacts/validation-oracle

# Run only after the experiment design is fixed.
python run.py evaluate --data artifacts/full-data \
  --compiled artifacts/compiled-full --mode oracle \
  --split test --final-test --out artifacts/test-oracle
python run.py evaluate --data artifacts/full-data \
  --compiled artifacts/compiled-full --mode pipeline \
  --split test --final-test --out artifacts/test-pipeline
```

For a no-retrieval ablation, compile a separate program with `--no-retrieval` and evaluate with that same flag. Use identical data, model, sample limits and optimization settings. For a zero-shot baseline omit `--compiled`. The loader rejects a compiled run whose model, generation settings, retrieval configuration or data manifest differs from evaluation. Oracle results must be labeled **gold flag/location supplied**; they are not detection or end-to-end scores.

Training samples are shuffled reproducibly with seed 42; validation is separate; test examples are never demonstrations. DSPy search and model generation may remain nondeterministic. Manifests record package versions, model/settings, dataset fingerprints, split hashes, source hash and selected correction IDs. Pin `--revision` to a dataset commit for exact reruns (the validated download resolved to `b7427f3f80c36f5a4f81173ff6e28bb333156db5`).

## Leakage checks and boundaries

The TF-IDF vocabulary and IDF are fitted on PMC only. All MS input texts, including test inputs, are used solely for corpus-overlap screening before optimization: this is a declared transductive decontamination step. Entire PMC articles are excluded if any case/window has cosine ≥0.85 or exact normalized containment with an MS input. Retained index IDF still reflects the pre-filter PMC corpus. No MS references, corrected notes, error types or annotation explanations enter retrieval. Training targets enter only DSPy training examples; evaluation references enter only scoring. The pipeline inference input is explicitly restricted to the original text and numbered sentences. Oracle mode additionally supplies the annotated target.

The index contains all retained PMC articles, including articles used by other project experiments for synthetic augmentation. If comparing against those experiments, document this shared source corpus. This is not an audit of foundation-model pretraining data. Lexical screening can miss paraphrased overlap; independent provenance and the audit reduce a known source-overlap concern but do not prove zero leakage. Inspect `overlap_audit.json` and sample retrievals before a full run.

The project already uses the cleaned Hugging Face MS version. [The official MEDEC repository](https://github.com/abachaa/MEDEC) recommends its original files for direct published-score comparisons. The implementation preserves the cleaned dataset's numbered boundaries. Two known test annotations differ from their segments: `ms-test-403` adds terminal punctuation; `ms-test-591` targets a substring in a merged segment. Oracle mode uses the annotated sentence and replaces only its corresponding span. Full-pipeline mode uses the supplied segment as-is; the merged segment can therefore produce a longer correction than the reference. These discrepancies are recorded in the data manifest, not silently relabeled.

## Outputs and scoring

Each evaluation writes `predictions.jsonl`, `metrics.json` and `manifest.json`. Predictions include retrieved passage provenance/scores, predicted location, corrected sentence and reconstructed text. Text outside the selected span is preserved verbatim. Failures remain in denominators with zero credit and make the command exit with an error; they are never dropped. Internal reasoning traces are not included in prediction exports, though compiled DSPy artifacts can contain generated demonstration reasoning.

Core metrics: ROUGE-1 and ROUGE-L F1 on gold error cases, per-error-type scores, plus detection/location accuracy and NA-aware composite ROUGE scores in full-pipeline mode. These are development metrics, not the official aggregate. ROUGE-L drives compilation; the paper's aggregate uses ROUGE-1, BERTScore and BLEURT-20.

For optional semantic scoring, install [BERTScore](https://github.com/Tiiiger/bert_score) and [BLEURT](https://github.com/google-research/bleurt), download BLEURT-20, and run in a compatible environment:

```bash
python score_semantic.py artifacts/test-oracle/predictions.jsonl \
  --bleurt-checkpoint /path/to/BLEURT-20 \
  --out artifacts/test-oracle/semantic_metrics.json
```

This reports the component means, their arithmetic aggregate and NA-aware composite, with explicit model settings. It does **not** claim to match the official evaluator configuration: verify BERTScore model/rescaling, BLEURT checkpoint and ROUGE settings against the [shared-task evaluation scripts](https://github.com/abachaa/MEDIQA-CORR-2024) before publishing a comparison. The semantic scorer has not been executed here; it needs the external model checkpoints and dependencies.

## Validation performed

Offline tests cover clinical sentence boundaries, annotation alignment, PMID-level overlap exclusion, clean-note handling, gold-free pipeline inputs, exact target-span replacement, failed-example denominators, and the real DSPy module interface with a dummy LM. Real MS schema validation covers 2,189 training, 574 validation and 597 test records. The bundled local pilot preparation uses the first 500 PMC patients; it is a retrieval/integration check, not a benchmark result. No real LM optimization or model evaluation has been run because no provider credentials were available.

References: [WangLab method](https://arxiv.org/pdf/2404.14544), [MS data](https://huggingface.co/datasets/mkieffer/MEDEC-MS), [PMC-Patients](https://huggingface.co/datasets/zhengyun21/PMC-Patients), [DSPy optimizer source](https://github.com/stanfordnlp/dspy/blob/main/dspy/teleprompt/random_search.py).
