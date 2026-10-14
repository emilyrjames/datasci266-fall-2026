# Beyond Detection: Generating Corrections for Medical Errors in Clinical Text
Medical errors in clinical documentation can result in incorrect diagnoses or treatments. This project will investigate models that can improve the automated correction of these errors in clinical text. Medical error correction is challenging because it requires both understanding the surrounding clinical context and applying specialized knowledge. Although LLMs perform well on medical exams, that knowledge hasn’t transferred to clinical tasks such as error detection and correction [1]. As LLMs are integrated into care, closing this knowledge-practice performance gap is critical for patient safety.

We will use the MEDEC-MS dataset [2], the first public benchmark for clinical error detection and correction, which includes both erroneous clinical notes and the corrected text. Our primary interest is in the generation of accurate corrections to notes with an error. If time permits, we will extend the task to include error identification and localization to create a full pipeline. This task set was previously workshopped at the 2024 NAACL conference, however the team with the highest accuracy used MedQA, the dataset MEDEC-MS was built from, potentially leading to test data leakage [3]. We would like to rebuild their pipeline with a different corpus, avoiding leakage, then compare our performance.

We will compare multiple generation architectures, starting with a general sequence-to-sequence transformer like T5 or BART, followed by a biomedical or clinical specific model like BioBART [4]. Finally, we will attempt to use an instruction-tuned LLM. Model fine-tuning will use a large clinical note corpus, like the PMC-Patients dataset [5], with noise injected to simulate errors. We’d like to additionally explore performance in models trained on additional clinical context via retrieval augmented generation (RAG) using an external biomedical knowledge corpus like PubMed or medical reference texts.

Evaluation will use MEDEC’s official metrics: ROUGE-1, BERTScore, BLEURT, and an aggregate score, across the five error types of MEDEC.

### References:
Gong et al. (2025) Knowledge-Practice Performance Gap in Clinical Large Language Models: Systematic Review of 39 Benchmarks; There is a significant gap in performance between knowledge and clinical practice for LLM applications, creating real safety risks for patients.

Abacha et al. (2024) MEDEC: A Benchmark for Medical Error Detection and Correction in Clinical Notes; Establishes MEDEC as a benchmark dataset for correction of clinical notes.

Abacha et al. (2024) Overview of the MEDIQA-CORR 2024 Shared Task on Medical Error Detection and Correction; Correctly detecting errors and their location in clinical text is of particular challenge with the MEDEC dataset.

Yuan et al. (2022) BioBART: Pretraining and Evaluation of A Biomedical Generative Language Model; Description of pretraining for BioBART and measured performance on NLP tasks. Interestingly, error correction is not mentioned.  

Zhao et al. (2023) A large-scale dataset of patient summaries for retrieval-based clinical decision support systems; 167k+ patient descriptions extracted from PubMed; provides a large external corpus of clinical cases and associated medical literature that can support domain adaptation and RAG.
