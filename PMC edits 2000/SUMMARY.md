# Batch summary

- Source: 167,034 CSV records.
- Eligible: 2,430 cases from 2,358 articles.
- Selected: 2,000 cases from 2,000 distinct articles, seed 42.
- Output: 2,000 originals plus 2,000 edited notes.
- Category: Diagnosis only; 58 substitution rules used.
- Structural validation: all 4,000 records passed.
- Clinical validity: not independently established; all approvals remain false.
- MEDEC overlap and actual tokenizer truncation: not checked.

## Distribution

| Source diagnosis | Edits |
|---|---:|
| adenocarcinoma | 663 |
| melanoma | 144 |
| squamous cell carcinoma | 141 |
| pneumothorax | 102 |
| meningioma | 60 |
| tuberculosis | 58 |
| schwannoma | 48 |
| hydrocephalus | 47 |
| lipoma | 47 |
| hemangioma | 45 |
| osteomyelitis | 37 |
| urothelial carcinoma | 35 |
| sarcoidosis | 30 |
| leiomyoma | 30 |
| osteosarcoma | 30 |
| endometriosis | 27 |
| thymoma | 26 |
| pheochromocytoma | 24 |
| subdural hematoma | 23 |
| angiosarcoma | 23 |
| papillary thyroid carcinoma | 22 |
| hydatid cyst | 21 |
| leiomyosarcoma | 20 |
| acute pancreatitis | 19 |
| acute appendicitis | 18 |
| renal cell carcinoma | 17 |
| seminoma | 16 |
| plasmacytoma | 14 |
| cholangiocarcinoma | 14 |
| glioblastoma | 13 |
| chondrosarcoma | 12 |
| epidural hematoma | 12 |
| small cell carcinoma | 12 |
| hemothorax | 11 |
| lymphangioma | 11 |
| mesothelioma | 11 |
| hepatocellular carcinoma | 11 |
| neurofibroma | 11 |
| multiple myeloma | 11 |
| pulmonary embolism | 11 |
| liposarcoma | 9 |
| osteochondroma | 9 |
| insulinoma | 8 |
| acute cholecystitis | 6 |
| basal cell carcinoma | 6 |
| ulcerative colitis | 5 |
| crohn's disease | 5 |
| aneurysmal bone cyst | 4 |
| histoplasmosis | 4 |
| rheumatoid arthritis | 4 |
| aspergillosis | 3 |
| ischemic stroke | 2 |
| intracerebral hemorrhage | 2 |
| prolactinoma | 2 |
| gastrointestinal stromal tumor | 1 |
| medullary thyroid carcinoma | 1 |
| nocardiosis | 1 |
| follicular thyroid carcinoma | 1 |

## Review limitations

Rules were iteratively tightened after assistant spot-checks exposed subtype, uncertainty, test-name, and organism-name substitutions. This is a development screen, not an independent or clinical review. Some remaining candidates may still be ambiguous or invalid. The final spot_check_40.md is a reproducible review queue, not an approved subset.

Adenocarcinoma accounts for 663/2,000 edits (33.15%). Repeated diagnosis evidence and oncology skew can make synthetic performance misleading. Evaluate any training benefit on held-out MEDEC and inspect per-category results.
