# Unpaired PMC detection dataset

4,000 training records: **2,000 unchanged existing synthetic error records + 2,000 newly sampled original PMC cases labeled presumed no-error**. All 4,000 have different patient IDs and source-article PMIDs. The paired dataset remains unchanged.

## Files

- `candidate_unpaired.jsonl`: errors followed by new controls, concatenated for training. Trainer shuffles during training.
- `retained_errors.jsonl`: exact copies of the 2,000 original edited JSON objects, including original IDs, text, and location labels.
- `sampled_no_error.jsonl`: the 2,000 new controls, with label 0 and null error-sentence locations.
- `no_error_source_rows.jsonl`: original CSV rows, source line numbers and token lengths for the new controls.
- `manifest.json`: hashes, sampling exclusions, counts, provenance and token/overlap audits.
- `sampling_rejections.json`: candidate IDs rejected after random-priority sampling, with reasons.
- `build_unpaired.py`: reproducible generation using the local source CSV and cached official MEDEC texts.

## Sampling

Seed 42. Exclude every patient and source article used by either variant of the original paired batch. Use the same 500–4,500-character eligibility range and whitespace normalization as the previous dataset. Assign random priorities to the remaining cases, retain the first 8,000 candidates in that order, and accept the first 2,000 passing the following checks:

1. A human-case cue and no animal-keyword match (heuristic, not manual adjudication).
2. A new source article, not already selected.
3. At most 1,536 tokens using T5-base with the actual detection prompt.
4. No normalized exact or high lexical overlap with either old PMC variant, any official MEDEC split, or previously selected controls. Near overlap is five-word-shingle Jaccard ≥0.8 or containment ≥0.9.

MEDEC labels/predictions are not used for screening. Lexical checks do not guarantee the absence of paraphrases. Existing errors are never regenerated or edited again. Controls are original case reports, so “no error” remains an assumption rather than a clinical verification; `approved_for_training` remains false for both classes.

## Interpretation

Paired examples within a training set are not themselves train/test leakage. This experiment removes pairing and article overlap between the two PMC classes. Random new controls can also change topic, length and writing-style distributions relative to the diagnosis-heavy synthetic errors. Any performance difference should therefore be described as an effect of **unpaired sampling**, not proof that the paired experiment leaked test data.

`pair_id` is retained as a source-case identifier for compatibility, but occurs only once in this dataset. Only `text` enters the model; identifiers, variants, annotations and label metadata are excluded from the input.

Source: the user's local PMC-Patients CSV. Retain PMC-Patients attribution and its CC BY-NC-SA 4.0 dataset terms when sharing derived data.
