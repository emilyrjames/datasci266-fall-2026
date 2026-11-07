"""Build/load article-disjoint PMC detection examples without clean counterparts."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from pmc_transfer_data import normalized, sha256_file, shingles


class OverlapIndex:
    """Incremental exact / five-word-shingle overlap screen; no clinical labels."""
    def __init__(self):
        self.rows = []
        self.features = []
        self.postings = defaultdict(list)
        self.exact = {}

    @staticmethod
    def features_for(text):
        return {hashlib.blake2b('\x1f'.join(s).encode(), digest_size=8).digest()
                for s in shingles(text)}

    def add(self, text, identifier, kind):
        features = self.features_for(text)
        i = len(self.rows)
        self.rows.append({'id': identifier, 'kind': kind})
        self.features.append(features)
        self.exact[normalized(text)] = i
        for feature in features:
            self.postings[feature].append(i)

    def hits(self, text):
        key = normalized(text)
        if key in self.exact:
            return [{**self.rows[self.exact[key]], 'exact': True}]
        features = self.features_for(text)
        intersections = Counter(i for feature in features for i in self.postings.get(feature, ()))
        result = []
        for i, common in intersections.items():
            other_size = len(self.features[i])
            jaccard = common / (len(features) + other_size - common)
            containment = common / min(len(features), other_size)
            if jaccard >= .8 or containment >= .9:
                result.append({**self.rows[i], 'exact': False, 'jaccard': jaccard, 'containment': containment})
        return result


def load_pmc_unpaired(folder, original_folder, expected_per_class=2000):
    folder, original_folder = Path(folder), Path(original_folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    data_file = folder / 'candidate_unpaired.jsonl'
    digest = sha256_file(data_file)
    if digest != manifest['artifact_sha256']['candidate_unpaired.jsonl']:
        raise ValueError('Unpaired data differs from the saved sampling manifest.')
    if sha256_file(original_folder / 'candidate_pairs.jsonl') != manifest['original_pairs_sha256']:
        raise ValueError('The original paired batch has changed since sampling.')
    original_rows = [json.loads(s) for s in (original_folder / 'candidate_pairs.jsonl').read_text().splitlines()]
    retained = {r['text_id']: r for r in original_rows if r['proposed_error_flag'] == 1}
    original_ids = {r['pair_id'] for r in original_rows}
    original_articles = {r['group_id'] for r in original_rows}
    rows = [json.loads(s) for s in data_file.read_text().splitlines()]
    counts = Counter(r['proposed_error_flag'] for r in rows)
    if counts != {0: expected_per_class, 1: expected_per_class}:
        raise ValueError(f'Unexpected class counts: {counts}')
    errors = [r for r in rows if r['proposed_error_flag'] == 1]
    clean = [r for r in rows if r['proposed_error_flag'] == 0]
    if {r['text_id']: r for r in errors} != retained:
        raise ValueError('Error records must be preserved exactly, including their text and labels.')
    if any(r['pair_id'] in original_ids or r['group_id'] in original_articles for r in clean):
        raise ValueError('A new no-error case overlaps an original error-source case/article.')
    for key in ('text_id', 'pair_id', 'group_id'):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f'Duplicate {key} in unpaired dataset.')
    if len({normalized(r['text']) for r in rows}) != len(rows):
        raise ValueError('Duplicate normalized text in unpaired dataset.')
    if any(r['proposed_error_sentence_id'] is not None for r in clean):
        raise ValueError('No-error examples must have null error sentence locations.')
    records = [dict(text_id=r['text_id'], text=r['text'], error_flag=int(r['proposed_error_flag']),
                    pair_id=r['pair_id'], group_id=r['group_id'], variant=r['variant']) for r in rows]
    audit = {'records': len(rows), 'error': counts[1], 'no_error': counts[0],
             'unique_articles': len(rows), 'retained_errors_unchanged': True,
             'no_error_source_articles_disjoint': True, 'sha256': {'candidate_unpaired.jsonl': digest},
             'source_approved_records': sum(bool(r['approved_for_training']) for r in rows),
             'labels': 'synthetic errors and presumed no-error source cases; not clinically verified',
             'sampling_manifest': manifest}
    return records, audit


def balanced_subset(records, per_class, seed=42, shortest=False):
    rng = random.Random(seed)
    selected = set()
    for label in (0, 1):
        pool = [r for r in records if r['error_flag'] == label]
        if shortest:
            pool.sort(key=lambda r: (len(r['text']), r['text_id']))
        else:
            rng.shuffle(pool)
        selected.update(r['text_id'] for r in pool[:per_class])
    return [r for r in records if r['text_id'] in selected]
