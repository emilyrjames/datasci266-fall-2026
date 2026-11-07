# Implementation validation — 2026-11-01

- Nine offline unit/integration tests passed, including real DSPy module calls, optimizer compilation and save/load using a dummy LM.
- All 3,360 MS records passed schema and split-overlap checks: 2,189 train, 574 validation, 597 test.
- All 1,849 gold-error target spans passed reconstruction checks with a dummy correction function; this is not a model-quality evaluation.
- Local preparation with the first 500 original PMC patients retained 1,752 passages. The configured overlap screen excluded zero PMIDs in this pilot. This does not establish absence of paraphrased overlap.
- A retrieval query returned three passages from distinct PMIDs.
- Python sources and notebook code cells compile.
- Two upstream annotation-span discrepancies are handled explicitly and recorded in the prepared data manifest.

Pilot files are in `artifacts/validated-pilot/` (ignored by Git). These can be reused with `--data artifacts/validated-pilot` for a small model smoke run. They do not contain the full PMC corpus.

No real model generation, prompt optimization, BERTScore, BLEURT-20, or benchmark evaluation was performed. Provider credentials were unavailable. Dummy-LM test scores are not research results.
