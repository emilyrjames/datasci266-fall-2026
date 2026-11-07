"""Keep existing errors and sample unrelated original PMC cases as controls."""
import argparse
from collections import Counter
import csv
import heapq
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'T5 Baseline'))
from pmc_transfer_data import load_pmc_pairs, sha256_file
from pmc_unpaired_data import OverlapIndex, load_pmc_unpaired
from datasets import Dataset
from transformers import AutoTokenizer

SEED = 42
PREFIX = 'Detect a medical error. Output no for no error or yes for error. Clinical text: '
ANIMAL = re.compile(r'\b(?:veterinar\w*|canine|feline|retriever|dog|dogs|cat|cats|equine|horse|horses|mare|foal|bovine|rabbit|rabbits|rat|rats|mouse|mice|porcine|pig|pigs|macaque|monkey|monkeys)\b', re.I)
HUMAN = re.compile(r'\b(?:patient|man|woman|boy|girl|male|female|infant|child)\b', re.I)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--medec-cache', type=Path, required=True, help='Official cached Arrow splits, read for text-only overlap checks.')
    args = parser.parse_args()
    destination = Path(__file__).resolve().parent
    source = ROOT / 'data' / 'PMC-Patients.csv'
    old = ROOT / 'PMC edits 2000'
    _, original_audit = load_pmc_pairs(old)
    original_rows = [json.loads(s) for s in (old / 'candidate_pairs.jsonl').read_text().splitlines()]
    errors = [r for r in original_rows if r['proposed_error_flag'] == 1]
    excluded_patients = {r['pair_id'] for r in original_rows}
    excluded_articles = {r['group_id'] for r in original_rows}
    assert len(errors) == 2000
    rng = random.Random(SEED)
    pool = []
    stats = Counter()
    # Random priorities provide a bounded-memory random order of eligible records.
    # All final exclusions depend on text/provenance, not validation outcomes.
    with source.open(newline='') as stream:
        for row_number, row in enumerate(csv.DictReader(stream), start=2):
            stats['source_rows'] += 1
            text = row['patient'].replace('\\n', ' ').replace('\r\n', '\n')
            if row['patient_uid'] in excluded_patients or row['PMID'] in excluded_articles:
                stats['excluded_old_patient_or_article'] += 1
                continue
            if not 500 <= len(text) <= 4500:
                stats['excluded_length'] += 1
                continue
            if not row['PMID'].strip():
                stats['excluded_missing_article'] += 1
                continue
            stats['initial_eligible'] += 1
            item = (-rng.random(), row_number, row)
            if len(pool) < 8000:
                heapq.heappush(pool, item)
            elif item > pool[0]:
                heapq.heapreplace(pool, item)
    print('Source screening:', dict(stats), flush=True)
    index = OverlapIndex()
    for row in original_rows:
        index.add(row['text'], row['text_id'], 'original_PMC_batch')
    medec_hashes = {}
    for split, count in [('train', 2189), ('validation', 574), ('test', 597)]:
        path = args.medec_cache / f'medec-ms-{split}.arrow'
        data = Dataset.from_file(str(path)).select_columns(['text_id', 'text'])
        assert len(data) == count
        medec_hashes[split] = sha256_file(path)
        for row in data:
            index.add(row['text'], row['text_id'], f'MEDEC_{split}')
    print('Overlap reference index ready.', flush=True)
    tokenizer = AutoTokenizer.from_pretrained('google-t5/t5-base', local_files_only=True)
    selected = []
    provenance = []
    rejected = []
    used_articles = set(excluded_articles)
    for priority, row_number, row in sorted(pool, key=lambda item: (-item[0], item[1])):
        text = row['patient'].replace('\\n', ' ').replace('\r\n', '\n')
        reason = None
        if row['PMID'] in used_articles:
            reason = 'already_used_article'
        elif ANIMAL.search(text) or not HUMAN.search(text[:1000]):
            reason = 'animal_or_missing_human_case_cue'
        else:
            ids = tokenizer(PREFIX + text, truncation=False)['input_ids']
            if len(ids) > 1536:
                reason = 'exceeds_1536_tokens'
            else:
                hits = index.hits(text)
                if hits:
                    reason = 'exact_or_near_text_overlap'
                    rejected.append({'patient_uid': row['patient_uid'], 'reason': reason, 'matches': hits})
        if reason:
            stats[reason] += 1
            if reason != 'exact_or_near_text_overlap':
                rejected.append({'patient_uid': row['patient_uid'], 'reason': reason})
            continue
        uid = row['patient_uid']
        record = dict(text_id=uid + '-unpaired-original', pair_id=uid, group_id=row['PMID'],
                      variant='unpaired_original', text=text,
                      proposed_error_flag=0, proposed_error_sentence_id=None, approved_for_training=False)
        selected.append(record)
        provenance.append(dict(**row, source_row_number=row_number, input_tokens=len(ids)))
        used_articles.add(row['PMID'])
        index.add(text, record['text_id'], 'new_no_error_case')
        if len(selected) % 500 == 0:
            print('Accepted no-error cases:', len(selected), flush=True)
        if len(selected) == 2000:
            break
    if len(selected) != 2000:
        raise RuntimeError(f'Only {len(selected)} candidates passed; expand reservoir, do not weaken exclusions.')
    rows = errors + selected  # Requested concatenation; Trainer shuffles during training.
    for name, values in [('retained_errors.jsonl', errors), ('sampled_no_error.jsonl', selected),
                         ('candidate_unpaired.jsonl', rows), ('no_error_source_rows.jsonl', provenance)]:
        with (destination / name).open('w') as stream:
            for value in values:
                stream.write(json.dumps(value, ensure_ascii=False) + '\n')
    (destination / 'sampling_rejections.json').write_text(json.dumps(rejected, indent=2))
    lengths = [len(tokenizer(PREFIX + r['text'], truncation=False)['input_ids']) for r in rows]
    assert max(lengths) <= 1536
    manifest = dict(seed=SEED, source_file=str(source), source_sha256=sha256_file(source),
                    original_pairs_sha256=original_audit['sha256']['candidate_pairs.jsonl'],
                    original_annotations_sha256=original_audit['sha256']['candidate_annotations.jsonl'],
                    sampling='Uniform seeded random priorities over length-eligible original PMC rows outside the old patient/article IDs; first 2,000 passing candidates from the first 8,000 priorities, at most one case per article.',
                    counts=dict(stats), error_records=2000, new_no_error_records=2000, total_records=4000,
                    distinct_patient_ids=len({r['pair_id'] for r in rows}),
                    distinct_article_ids=len({r['group_id'] for r in rows}),
                    retained_errors_unchanged=True, all_new_no_error_articles_disjoint=True,
                    overlap_screen={'references': 'All 4,000 old PMC variants, all official MEDEC texts, and previously accepted new controls', 'exact': 'case/punctuation/whitespace normalized', 'near': '5-word shingle Jaccard >= .8 or containment >= .9', 'accepted_matches': 0, 'semantic_overlap_not_ruled_out': True},
                    medec_arrow_sha256=medec_hashes, tokenizer='google-t5/t5-base',
                    token_audit={'max': max(lengths), 'above_1536': sum(x > 1536 for x in lengths), 'above_512': sum(x > 512 for x in lengths)},
                    labels='Original case reports are presumed no-error, not clinically verified; existing errors retain provisional labels.',
                    normalization='Same as paired experiment: literal backslash-n -> space, CRLF -> LF.',
                    topic_matching='Not performed: new controls are random original cases, not diagnosis-matched counterparts.',
                    artifact_sha256={name: sha256_file(destination / name) for name in ['retained_errors.jsonl', 'sampled_no_error.jsonl', 'candidate_unpaired.jsonl', 'no_error_source_rows.jsonl', 'sampling_rejections.json']})
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    _, audit = load_pmc_unpaired(destination, old)
    print('Validated:', {k: audit[k] for k in ['records', 'error', 'no_error', 'unique_articles', 'retained_errors_unchanged']}, flush=True)
    print('Token audit:', manifest['token_audit'], flush=True)


if __name__ == '__main__':
    main()
