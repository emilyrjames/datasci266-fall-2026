# Detection-only experiment

Open [the detection notebook](../qwen/pmc-retrieval/ms_pmc_detection.ipynb), using your existing Python environment and prepared dataset. The notebook is configured for local `ollama_chat/qwen3:8b` at `http://localhost:11434/v1`, and creates fresh timestamped output directories on each run.

Detection-only uses the same PMC evidence-conditioned detector as the full pipeline, but stops at the predicted error flag. It never constructs or runs correction/localization modules. Both clean and erroneous MS notes are included; gold locations, error sentences, correction references and error categories are not model inputs. This is an adaptation of the paper's method to an independent corpus, not its original MedQA answer-comparison detector.

## Evaluate without optimization

From your existing notebook, after defining MODEL, DATA and run:

```python
run("evaluate", "--data", DATA, "--model", MODEL,
    "--mode", "detection", "--limit", 20,
    "--out", "artifacts/detection-pilot")
```

Use a fresh output folder on reruns. Remove `--limit`, `20` to evaluate the full validation set (574 notes). The `DATA` directory controls the retrieval corpus; if it was prepared with only 500 PMC patients, results are for that restricted corpus. This mode needs only an error/no-error label for evaluation, not correction annotations.

## Optimize only detection

```python
run("compile", "--data", DATA, "--model", MODEL,
    "--detector-only", "--train-limit", 20, "--val-limit", 10,
    "--demos", 4, "--candidates", 2,
    "--out", "artifacts/compiled-detector-pilot")

run("evaluate", "--data", DATA, "--model", MODEL,
    "--mode", "detection", "--compiled", "artifacts/compiled-detector-pilot",
    "--out", "artifacts/detection-compiled-validation")
```

The limits above are a small pilot. Both classes must occur in the selected training and validation samples; increase limits if the check fails. Remove limits for full train/validation optimization. The existing defaults remain 20 demonstrations and 8 candidate programs; example pilot settings reduce local runtime. Compilation optimizes detection accuracy and saves `detector.json` plus a manifest with detector training/validation IDs. It does not compile a correction model. Detection-only evaluation can also load the detector from an older `--with-detector` compilation.

Validation used by the optimizer is model-selection data, not a final independent score. After fixing the experiment design, add `--split test --final-test` to evaluation for the 597-note test split. For a no-retrieval comparison, compile and evaluate with `--no-retrieval` in separate output folders.

## Results

`metrics.json` reports accuracy, error-class precision/recall/F1, macro F1, specificity, balanced accuracy, class counts, coverage and a confusion matrix. Matrix rows are gold `[no_error, error]`; columns are predicted `[no_error, error, failed]`. There are no sentence-correction scores in detection mode. Undefined precision/recall/F1 denominators use zero; balanced accuracy is null if either gold class is missing among completed examples.

A failed model call is recorded separately, counts as incorrect in overall accuracy, and makes the command exit with an error after saving results. If any calls fail, primary precision/recall/F1 metrics are null, and explicitly labeled `completed_only` diagnostics describe the successful subset. Do not report partial diagnostics as full benchmark results. Underlying exceptions are now printed to the notebook output, making failures such as an incorrect Ollama address visible.

`predictions.jsonl` contains the note ID, predicted and gold flag, retrieval provenance, and status. It omits correction references and localization labels. `manifest.json` records configuration, dataset-manifest hash and package versions. A hard boolean check rejects malformed detector outputs rather than treating strings such as `"false"` as true.

## Validation

Offline tests cover detection-only compilation and loading, both-class selection, no correction/localization construction, reference-free inference, no-retrieval bypass, malformed outputs, known confusion-matrix metrics, and failure accounting. Existing correction tests are also retained. No real-model detection benchmark is bundled with this change.
