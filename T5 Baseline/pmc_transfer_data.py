"""Data validation and text-only overlap screening for PMC -> MEDEC training."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def normalized(text):
    # Ignore capitalization, punctuation and whitespace for overlap screening.
    return ' '.join(re.findall(r'\w+', text.lower()))


def load_pmc_pairs(folder, expected_pairs=2000):
    """Keep provisional source labels and flags intact; map copies for training."""
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    hashes = {}
    for name in ('candidate_pairs.jsonl', 'candidate_annotations.jsonl'):
        hashes[name] = sha256_file(folder / name)
        expected = manifest.get('artifact_sha256', {}).get(name)
        if expected and hashes[name] != expected:
            raise ValueError(f'{name} differs from the batch manifest; inspect the changed data.')
    def read(name):
        return [json.loads(line) for line in (folder / name).read_text().splitlines() if line.strip()]
    pairs = read('candidate_pairs.jsonl')
    annotations = read('candidate_annotations.jsonl')
    if len(pairs) != 2 * expected_pairs or len(annotations) != expected_pairs:
        raise ValueError('Unexpected PMC batch size.')
    by_pair = defaultdict(dict)
    seen_ids = set()
    for row in pairs:
        if row['text_id'] in seen_ids or row['variant'] in by_pair[row['pair_id']]:
            raise ValueError('Repeated record ID or pair variant.')
        seen_ids.add(row['text_id'])
        by_pair[row['pair_id']][row['variant']] = row
    if len(by_pair) != expected_pairs or len({a['pair_id'] for a in annotations}) != expected_pairs:
        raise ValueError('Repeated or missing pair IDs.')
    for annotation in annotations:
        variants = by_pair[annotation['pair_id']]
        if set(variants) != {'original', 'edited'}:
            raise ValueError('Each case must have exactly one original and one edited record.')
        original, edited = variants['original'], variants['edited']
        sid = annotation['sentence_id']
        if len(original['sentences']) != len(edited['sentences']):
            raise ValueError('Sentence counts differ within a pair.')
        changed = [i for i, (a, b) in enumerate(zip(original['sentences'], edited['sentences'])) if a != b]
        if changed != [sid]:
            raise ValueError('Edit does not match its sentence location.')
        if (original['proposed_error_flag'], original['proposed_error_sentence_id']) != (0, None):
            raise ValueError('Invalid original label.')
        if (edited['proposed_error_flag'], edited['proposed_error_sentence_id']) != (1, sid):
            raise ValueError('Invalid edited label.')
        if original['group_id'] != edited['group_id'] or original['group_id'] != annotation['PMID']:
            raise ValueError('Source-article groups do not agree.')
        lo, hi = annotation['source_sentence_char_span']
        if original['text'][lo:hi] != annotation['original_sentence']:
            raise ValueError('Stored original text does not match the annotated sentence.')
        expected_edit = original['text'][:lo] + annotation['edited_sentence'] + original['text'][hi:]
        if edited['text'] != expected_edit:
            raise ValueError('Unexpected modification outside the annotated sentence.')
    groups = {r['group_id'] for r in pairs}
    if len(groups) != expected_pairs:
        raise ValueError('Expected one unique article per pair in this batch.')
    records = [dict(text_id=r['text_id'], text=r['text'], error_flag=int(r['proposed_error_flag']),
                    pair_id=r['pair_id'], group_id=r['group_id'], variant=r['variant']) for r in pairs]
    audit = dict(pairs=expected_pairs, records=len(records), unique_articles=len(groups),
                 no_error=sum(r['error_flag'] == 0 for r in records),
                 error=sum(r['error_flag'] == 1 for r in records), sha256=hashes,
                 source_approved_records=sum(bool(r['approved_for_training']) for r in pairs),
                 labels='provisional synthetic labels, explicitly requested for this experiment')
    return records, audit


def shingles(text, size=5):
    words = normalized(text).split()
    if len(words) < size:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}


def screen_medec_overlap(pmc_records, medec_text_records, jaccard_threshold=0.8, containment_threshold=0.9):
    """Screen all PMC variants against MEDEC text/IDs, never test labels.

    Exact normalized matches or high five-word-shingle similarity are reported.
    This heuristic does not establish the absence of semantic/paraphrase overlap.
    """
    references = list(medec_text_records)
    reference_sets = [shingles(r['text']) for r in references]
    exact = defaultdict(list)
    inverted = defaultdict(set)
    for i, (row, features) in enumerate(zip(references, reference_sets)):
        exact[normalized(row['text'])].append(i)
        for feature in features:
            inverted[feature].add(i)
    hits = []
    for row in pmc_records:
        features = shingles(row['text'])
        intersections = defaultdict(int)
        for feature in features:
            for i in inverted.get(feature, ()):
                intersections[i] += 1
        exact_indices = set(exact.get(normalized(row['text']), ()))
        for i in set(intersections) | exact_indices:
            overlap = intersections.get(i, 0)
            other = reference_sets[i]
            union = len(features) + len(other) - overlap
            jaccard = overlap / union if union else 0.0
            containment = overlap / min(len(features), len(other)) if features and other else 0.0
            is_exact = i in exact_indices
            if is_exact or jaccard >= jaccard_threshold or containment >= containment_threshold:
                ref = references[i]
                hits.append(dict(pmc_text_id=row['text_id'], pair_id=row['pair_id'],
                                 medec_text_id=ref['text_id'], medec_split=ref['split'],
                                 exact=is_exact, jaccard=jaccard, containment=containment))
    return hits


def short_pair_subset(records, pair_count=2):
    """Smoke testing only: retain both variants of the shortest complete pairs."""
    lengths = defaultdict(int)
    for row in records:
        lengths[row['pair_id']] = max(lengths[row['pair_id']], len(row['text']))
    ids = set(sorted(lengths, key=lambda pair: (lengths[pair], pair))[:pair_count])
    return [row for row in records if row['pair_id'] in ids]
