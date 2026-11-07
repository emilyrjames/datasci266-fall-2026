"""Validate exported records independently and write human-readable review."""
import collections
import hashlib
import json
import random
from pathlib import Path

P=Path(__file__).resolve().parent
def read(name):
    return [json.loads(s) for s in (P/name).read_text().splitlines()]

annotations=read('candidate_annotations.jsonl')
pairs=read('candidate_pairs.jsonl')
sources=read('sampled_cases.jsonl')
assert len(annotations)==2000 and len(pairs)==4000 and len(sources)==2000
assert len({x['patient_uid'] for x in sources})==2000
assert len({x['PMID'] for x in sources})==2000
assert len({x['source_text_hash'] for x in annotations})==2000
source_map={x['patient_uid']:x for x in sources}
by_pair=collections.defaultdict(dict)
for row in pairs:
    assert row['variant'] not in by_pair[row['pair_id']]
    by_pair[row['pair_id']][row['variant']]=row
    assert row['approved_for_training'] is False
    assert row['numbered_text']=='\n'.join(f'{j} {s}' for j,s in enumerate(row['sentences']))
for annotation in annotations:
    uid=annotation['pair_id'];original=by_pair[uid]['original'];edited=by_pair[uid]['edited']
    raw=source_map[uid]['patient'];expected=raw.replace('\\n',' ').replace('\r\n','\n')
    assert original['text']==expected
    assert original['group_id']==edited['group_id']==annotation['PMID']==source_map[uid]['PMID']
    old=original['sentences'];new=edited['sentences'];sid=annotation['sentence_id']
    assert len(old)==len(new)
    assert [j for j in range(len(old)) if old[j]!=new[j]]==[sid]
    assert old[sid]==annotation['original_sentence'] and new[sid]==annotation['edited_sentence']
    a,b=annotation['source_sentence_char_span'];x,y=annotation['edit_start'],annotation['edit_end']
    assert expected[a:b]==old[sid]
    assert old[sid][x:y]==annotation['original_span']
    assert new[sid]==old[sid][:x]+annotation['replacement_span']+old[sid][y:]
    assert edited['text']==expected[:a]+new[sid]+expected[b:]
    assert original['proposed_error_flag']==0 and original['proposed_error_sentence_id'] is None
    assert edited['proposed_error_flag']==1 and edited['proposed_error_sentence_id']==sid
    assert annotation['supporting_sentence_ids'] and sid not in annotation['supporting_sentence_ids']
    for j in annotation['supporting_sentence_ids']:
        assert 0<=j<len(old) and old[j]==new[j]
        assert annotation['source_diagnosis'].lower() in old[j].lower()
    assert annotation['approved_for_training'] is False

manifest=json.loads((P/'manifest.json').read_text())
h=hashlib.sha256()
with open(manifest['source_file'],'rb') as f:
    for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
manifest['source_sha256']=h.hexdigest()
manifest['structural_validation']={'passed':True,'cases_checked':2000,'records_checked':4000,'single_sentence_change':True,'single_span_replacement':True,'unchanged_context_preserved':True,'labels_align':True,'unique_patient_uids':True,'unique_article_pmids':True,'original_source_preserved':True,'medical_correctness':'not_established','tokenizer_truncation':'not_checked'}
manifest['artifact_sha256']={name:hashlib.sha256((P/name).read_bytes()).hexdigest() for name in ['candidate_annotations.jsonl','candidate_pairs.jsonl','sampled_cases.jsonl','editing_rules.json','build_dataset.py']}
manifest['sentence_count_range']=[min(len(a['original_sentences']) for a in annotations),max(len(a['original_sentences']) for a in annotations)]
manifest['sentence_position_quartiles']=dict(collections.Counter(str(min(3,int(a['sentence_id']/len(a['original_sentences'])*4))) for a in annotations))
(P/'manifest.json').write_text(json.dumps(manifest,indent=2))

intro=['# Review: 2,000 draft diagnosis edits','',
    '**All candidates are unapproved.** This is a rule-based diagnosis-only batch, not 2,000 individually clinically reviewed edits. Sentence IDs are zero-based. See README.md for sampling, limitations, and use.','',
    'Each item shows the original sentence, edited sentence, and unchanged supporting sentences. Full case context is in candidate_annotations.jsonl and candidate_pairs.jsonl. Repeated diagnosis evidence can refer to different lesions or time points; confirm the relationship before accepting.','']
def render(items):
    lines=list(intro)
    for a in items:
        lines += [f"## {a['patient_uid']} — sentence {a['sentence_id']}",'',f"Source: [PMID {a['PMID']}]({a['source_url']}) · rule: {a['rule_id']}",'','**Original:** '+a['original_sentence'],'','**Edited:** '+a['edited_sentence'],'','**Unchanged supporting context:**','']
        lines += [f"- Sentence {j}: {a['original_sentences'][j]}" for j in a['supporting_sentence_ids']]
        lines += ['','**Decision:** pending — source cleanliness, same lesion/time point, replacement validity, and segmentation require review.','']
    return '\n'.join(lines)
(P/'review.md').write_text(render(annotations))
sample=random.Random(2026).sample(annotations,40)
(P/'spot_check_40.md').write_text(render(sample))
(P/'spot_check_ids.json').write_text(json.dumps([a['patient_uid'] for a in sample],indent=2))
print(json.dumps({'cases':len(annotations),'records':len(pairs),'unique_articles':2000,'structural_checks':'passed','rules_used':len(manifest['rule_counts']),'largest_rules':collections.Counter(manifest['rule_counts']).most_common(10)},indent=2))
