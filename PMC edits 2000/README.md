# PMC-Patients: 2,000 candidate diagnosis edits

This batch contains 2,000 source cases and one edited counterpart per case: 4,000 draft detection/localization records. It uses deterministic, auditable diagnosis substitutions, not individual LLM generation or clinical validation. All proposed labels remain pending review. The input CSV is unchanged.

## Scope and sampling

The bulk editing method deliberately differs from the hand-authored five-case pilot: it only makes **Diagnosis** edits, and requires an additional affirmative sentence naming the original diagnosis. This provides traceable supporting context but also creates repetition shortcuts. It does not cover all five MEDEC categories or establish that every alternative is clinically impossible. Two diagnoses can coexist, different lesions can have different diagnoses, and a case can describe evolving conclusions. These issues require review.

Cases are sampled with seed 42 from the eligible subset, with at most one case per PMID. This is not a simple random sample of the full PMC-Patients file. Eligibility requires 500–4,500 normalized characters, 4–35 automatically segmented sentences, a supported diagnosis phrase and an editable affirmative sentence. Animal keywords, explicit diagnostic revisions, candidate negation/uncertainty, pre-existing mentions of the replacement diagnosis, disease-specific stage/subtype combinations, and exact normalized duplicates are filtered. The generic lymphoma-to-sarcoma rule was removed after spot-checking exposed invalid retained subtype wording. These heuristics may exclude suitable cases and cannot guarantee clean controls.

The original and edited versions differ in exactly one sentence and one diagnostic span (with a/an adjusted where needed). Source text is retained verbatim in `sampled_cases.jsonl`. Both model-facing versions normalize literal backslash-n sequences to spaces and CRLF to LF; sentence IDs refer to the stored sentence arrays, not an external tokenizer. Sentence boundaries remain subject to review.

## Files

- `candidate_pairs.jsonl`: 4,000 draft records, including full text, numbered text, sentence arrays, pair/group identifiers, proposed error flag and proposed sentence ID.
- `candidate_annotations.jsonl`: 2,000 edit records, original/replacement spans, source citations, supporting sentence IDs, rule IDs, rationale, and review flags.
- `sampled_cases.jsonl`: 2,000 source CSV rows with provenance, including unmodified patient text.
- `manifest.json`: exact source hash, counts, sampling method, category/rule distribution, and validation results.
- `review.md`: every original/edited sentence pair, with links and supporting sentences.
- `spot_check_40.md`: a separate reproducible sample for focused review.
- `validate_and_review.py`: independent exported-record checks, source hashing, and review-file generation.
- `editing_rules.json`: the explicit diagnosis substitution dictionary.
- `build_dataset.py`: reproducible generation with no API calls or model downloads. Run with Python 3 from any directory; output is written beside the script. `--scan-only` inspects eligibility without exporting the dataset.

## Labels and model inputs

For the original candidate, `proposed_error_flag` is 0 and `proposed_error_sentence_id` is null. For the edited candidate, the flag is 1 and the location is the **zero-based** changed sentence index. Every record has `approved_for_training: false`. Approval is not implied by a successful structural check or by inclusion in this batch.

Feed only `numbered_text` (or `text`, as appropriate) to the model. Do not include the title, rule, variant, rationale, identifiers, paired clean text, or supporting sentence IDs as features: these expose the answer. The IDs exist for joining, auditing, and grouping, not prediction.

Keep both variants together in any split, grouped by PMID. This batch is intended for augmentation training; evaluate on held-out MEDEC, not just synthetic examples. Check near-duplicate overlap against MEDEC before training. Actual model-tokenizer truncation has not been checked: reject or appropriately handle cases where the target or supporting context is outside the model's context window.

## Review before training

Confirm that the source is a suitable clean control, the original and supporting claims refer to the same lesion and time point, the replacement creates a clinical error rather than a plausible alternative, and the sentence boundaries are correct. Reject uncertain examples. Record independent/human review separately from these structural checks. A structurally valid edit is not necessarily a medically valid error.

The observed source diagnosis is the evidence used by the rule; no external clinical references have been independently checked for the 2,000 cases. Source links are provenance links, not a claim that each linked paper was read.

Use this as a separate experiment: MEDEC-only versus this synthetic diagnosis batch followed by MEDEC fine-tuning. Report performance by MEDEC category, including whether diagnosis gains come at the expense of other categories.

Source dataset: https://huggingface.co/datasets/zhengyun21/PMC-Patients (CC BY-NC-SA 4.0 as described by its dataset card). Retain its attribution and licensing when sharing derived data.
