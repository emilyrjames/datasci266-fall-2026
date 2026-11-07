"""Reproducible source-supported synthetic diagnosis edits; no model/API calls."""
import argparse
import collections
import csv
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/Users/emilyjames/Documents/DATASCI 266 NLP/Project/data/PMC-Patients.csv')
SEED = 42
# Alternatives are competing diagnostic concepts, not synonyms. Each must still
# be reviewed in the individual clinical context. Never edit treatment history.
SWAPS = {
    'adenocarcinoma': 'squamous cell carcinoma',
    'squamous cell carcinoma': 'adenocarcinoma',
    'basal cell carcinoma': 'squamous cell carcinoma',
    'hepatocellular carcinoma': 'cholangiocarcinoma',
    'cholangiocarcinoma': 'hepatocellular carcinoma',
    'renal cell carcinoma': 'urothelial carcinoma',
    'papillary thyroid carcinoma': 'medullary thyroid carcinoma',
    'medullary thyroid carcinoma': 'papillary thyroid carcinoma',
    'follicular thyroid carcinoma': 'papillary thyroid carcinoma',
    'urothelial carcinoma': 'squamous cell carcinoma',
    'small cell carcinoma': 'squamous cell carcinoma',
    'glioblastoma': 'meningioma',
    'meningioma': 'schwannoma',
    'schwannoma': 'meningioma',
    'neurofibroma': 'schwannoma',
    'melanoma': 'squamous cell carcinoma',
    'lipoma': 'liposarcoma',
    'liposarcoma': 'lipoma',
    'leiomyoma': 'leiomyosarcoma',
    'leiomyosarcoma': 'leiomyoma',
    'osteosarcoma': 'chondrosarcoma',
    'chondrosarcoma': 'osteosarcoma',
    'osteochondroma': 'chondrosarcoma',
    'hemangioma': 'angiosarcoma',
    'angiosarcoma': 'hemangioma',
    'lymphangioma': 'hemangioma',
    'multiple myeloma': 'metastatic carcinoma',
    'plasmacytoma': 'lymphoma',
    'seminoma': 'embryonal carcinoma',
    'thymoma': 'lymphoma',
    'mesothelioma': 'adenocarcinoma',
    'gastrointestinal stromal tumor': 'leiomyoma',
    'gastrointestinal stromal tumour': 'leiomyoma',
    'tuberculosis': 'sarcoidosis',
    'sarcoidosis': 'tuberculosis',
    'pulmonary embolism': 'pneumonia',
    'hemothorax': 'pneumothorax',
    'pneumothorax': 'hemothorax',
    'hydrocephalus': 'cerebral atrophy',
    'ischemic stroke': 'intracerebral hemorrhage',
    'intracerebral hemorrhage': 'ischemic stroke',
    'subdural hematoma': 'epidural hematoma',
    'epidural hematoma': 'subdural hematoma',
    'acute pancreatitis': 'acute cholecystitis',
    'acute cholecystitis': 'acute pancreatitis',
    'acute appendicitis': 'diverticulitis',
    'ulcerative colitis': "Crohn's disease",
    "Crohn's disease": 'ulcerative colitis',
    'endometriosis': 'adenocarcinoma',
    'rheumatoid arthritis': 'osteoarthritis',
    'osteomyelitis': 'osteosarcoma',
    'aneurysmal bone cyst': 'osteosarcoma',
    'aspergillosis': 'tuberculosis',
    'cryptococcosis': 'tuberculosis',
    'histoplasmosis': 'tuberculosis',
    'nocardiosis': 'tuberculosis',
    'hydatid cyst': 'abscess',
    'pheochromocytoma': 'adrenal cortical adenoma',
    'insulinoma': 'gastrinoma',
    'prolactinoma': 'craniopharyngioma',
}
TERMS = re.compile(r'\b(?:' + '|'.join(re.escape(x) for x in sorted(SWAPS, key=len, reverse=True)) + r')\b', re.I)
ASSERTION = re.compile(r'\b(?:diagnos(?:is|ed)|confirmed|consistent with|compatible with|revealed|demonstrated|showed|identified)\b', re.I)
UNCERTAIN = re.compile(r'\b(?:no|not|without|negative|exclude\w*|ruled? out|rule out|suspect\w*|suspici\w*|possib\w*|probab\w*|provisional|prelimin\w*|question\w*|preoperative|likely|differential|initial\w*|presum\w*|suggest\w*|concern|versus|vs|history|previous\w*|prior|misdiagnos\w*|instead|rather|consider\w*|doubt\w*|cannot|could|might|family|father|mother|sister|brother)\b', re.I)
ANIMAL = re.compile(r'\b(?:veterinar\w*|canine|feline|retriever|dog|dogs|cat|cats|equine|horse|horses|mare|foal|bovine|rabbit|rabbits|rat|rats|mouse|mice|porcine|pig|pigs|macaque|monkey|monkeys)\b', re.I)
EVOLUTION = re.compile(r'\b(?:misdiagnos\w*|diagnosis was revised|diagnosis was changed|initial diagnosis|provisional diagnosis|differential diagnosis)\b', re.I)
ABBREVIATIONS = {'fig','figs','dr','mr','mrs','ms','prof','vs','etc','inc','approx','st','no','vol','ref','refs'}

def split_sentences(text):
    """Conservative span segmentation; preserves all characters in full text.

    Only split outside brackets, protect decimals and common abbreviations.
    Boundaries are automatic and still need human review.
    """
    spans=[]; start=0; depth=0
    for i,ch in enumerate(text):
        if ch in '([{': depth+=1
        elif ch in ')]}': depth=max(0,depth-1)
        if ch not in '.!?' or depth: continue
        if ch=='.':
            if i and i+1<len(text) and text[i-1].isdigit() and text[i+1].isdigit(): continue
            word=re.search(r'([A-Za-z]+)$',text[max(0,i-35):i])
            if word and word.group(1).lower() in ABBREVIATIONS: continue
        j=i+1
        while j<len(text) and text[j] in '\"\u201d\u2019':j+=1
        if j<len(text) and not text[j].isspace():continue
        k=j
        while k<len(text) and text[k].isspace():k+=1
        if k<len(text) and not (text[k].isupper() or text[k].isdigit()):continue
        if text[start:j].strip():spans.append((start,j))
        start=k
    if text[start:].strip():spans.append((start,len(text)))
    return spans

def candidates(text, sentences):
    matches=list(TERMS.finditer(text))
    if not matches:return []
    found=[]
    for sid,s in enumerate(sentences):
        if not 30<=len(s)<=650 or not ASSERTION.search(s) or UNCERTAIN.search(s):continue
        if re.search(r'\b(?:either|peroperative|intraoperative diagnosis)\b',s,re.I):continue
        term_matches=list(TERMS.finditer(s))
        # Avoid collision within a compound or multiple diagnoses in a sentence.
        if len(term_matches)!=1:continue
        m=term_matches[0];term=m.group().lower()
        # A test name, organism name, or drug indication is not a diagnostic
        # conclusion merely because a separate clause contains "showed".
        before=s[:m.start()];after=s[m.end():]
        if not ASSERTION.search(before) and not re.search(r'\b(?:diagnosed|confirmed)\b',after,re.I):continue
        if re.search(r'(?:\bM\.|\bMycobacterium)\s*$',before,re.I):continue
        if re.match(r'\s+(?:antibody|test|therapy|treatment|cells|multiforme)\b',after,re.I):continue
        key=next((x for x in SWAPS if x.lower()==term),None)
        replacement=SWAPS[key]
        # Do not carry disease-specific stage or subtype wording into an
        # incompatible replacement merely to increase the available sample.
        if re.search(r'\b(?:stage|grade)\s*[-:]?\s*(?:[IVX]+|[0-9])',s,re.I):continue
        if re.search(r'\b(?:mucinous|myxoid|epithelioid|papillary|follicular|spindle.cell|clear.cell|anaplastic|serous|endometrioid|meningothelial|infective|chronic|obstructive|communicating|noncommunicating|ductal|tubular|osteoblastic|plasmocytoid|plasmacytoid|congenital|involuting|dedifferentiated|apocrine|antibiotic.resistant)\b',s[max(0,m.start()-80):m.start()],re.I):continue
        if re.search(r'\b(?:Gleason|multiforme|follicular morphology|mucin.producing|mucus.producing|tubular/intestinal)\b',s,re.I):continue
        if re.search(r'\b(?:characteristic|typical|preliminary|squamous differentiation)\b',s,re.I):continue
        if re.match(r'\s+crisis\b',s[m.end():],re.I):continue
        if replacement in {'lipoma','leiomyoma','hemangioma'} and re.search(r'\b(?:malignant|differentiated|metasta\w*|grade)\b',s,re.I):continue
        if replacement not in {'lipoma','leiomyoma','hemangioma','schwannoma','meningioma'} and re.search(r'\bbenign\b',s,re.I):continue
        if re.search(r'\b'+re.escape(replacement)+r'\b',text,re.I):continue
        evidence=[]
        for j,other in enumerate(sentences):
            if j==sid or UNCERTAIN.search(other):continue
            if re.search(r'\b'+re.escape(key)+r'\b',other,re.I) and ASSERTION.search(other):evidence.append(j)
        if not evidence:continue
        if m.group()[0].isupper():replacement=replacement[0].upper()+replacement[1:]
        # Keep the original article grammatical after a/an substitutions.
        left=s[:m.start()];start=m.start();old=m.group()
        art=re.search(r'\b([Aa])n? $',left)
        if art:
            old=left[art.start():]+old;start=art.start()
            a='an' if replacement[0].lower() in 'aeiou' else 'a'
            if art.group()[0].isupper():a=a.capitalize()
            replacement=a+' '+replacement
        edited=s[:start]+replacement+s[m.end():]
        found.append(dict(sentence_id=sid,original_sentence=s,edited_sentence=edited,original_span=old,replacement_span=replacement,edit_start=start,edit_end=m.end(),source_diagnosis=key,replacement_diagnosis=SWAPS[key],supporting_sentence_ids=evidence,rule_id=key.lower().replace(' ','_')))
    return found

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--count',type=int,default=2000);parser.add_argument('--scan-only',action='store_true');parser.add_argument('--refresh-cache',action='store_true',help='Development only: reapply stricter candidate rules to the latest eligible pool.');args=parser.parse_args()
    rng=random.Random(SEED);eligible=[];counts=collections.Counter();seen=set()
    if args.refresh_cache:
        counts.update(json.loads((ROOT/'manifest.json').read_text())['counts'])
        for item in json.loads(Path('/tmp/pmc_edit_eligible_latest.json').read_text()):
            opts=candidates(item['text'],item['sentences'])
            if opts:
                item['options']=opts;eligible.append(item)
    else:
      with SOURCE.open(newline='') as f:
        for rownum,r in enumerate(csv.DictReader(f),start=2):
            counts['source_rows']+=1
            raw=r['patient'];text=raw.replace('\\n',' ').replace('\r\n','\n')
            if not 500<=len(text)<=4500:counts['excluded_length']+=1;continue
            lower_text=text.lower()
            if not any(term.lower() in lower_text for term in SWAPS):counts['no_target_diagnosis']+=1;continue
            if ANIMAL.search(text):counts['excluded_animal_keyword']+=1;continue
            if EVOLUTION.search(text):counts['excluded_diagnostic_evolution']+=1;continue
            key=hashlib.sha256(re.sub(r'\s+',' ',text).strip().lower().encode()).hexdigest()
            if key in seen:counts['excluded_duplicate_text']+=1;continue
            seen.add(key)
            if not TERMS.search(text):continue
            spans=split_sentences(text);sentences=[text[a:b] for a,b in spans]
            if not 4<=len(sentences)<=35:continue
            opts=candidates(text,sentences)
            if not opts:continue
            eligible.append(dict(row=r,row_number=rownum,text=text,spans=spans,sentences=sentences,options=opts,source_text_hash=key))
    counts['eligible_cases']=len(eligible)
    counts['eligible_articles']=len({x['row']['PMID'] for x in eligible})
    print(json.dumps(counts,indent=2),flush=True)
    # A review/reselection reserve stays outside the delivered training files.
    Path('/tmp/pmc_edit_eligible_latest.json').write_text(json.dumps(eligible,ensure_ascii=False))
    if args.scan_only:
        (ROOT/'scan_examples.json').write_text(json.dumps([dict(patient_uid=x['row']['patient_uid'],sentences=x['sentences'],options=x['options']) for x in rng.sample(eligible,min(20,len(eligible)))],ensure_ascii=False,indent=2))
        return
    # Shuffle eligible cases then take at most one per source article.
    rng.shuffle(eligible);chosen=[];articles=set()
    for item in eligible:
        pmid=item['row']['PMID']
        if not pmid or pmid in articles:continue
        articles.add(pmid);chosen.append(item)
        if len(chosen)==args.count:break
    if len(chosen)!=args.count:raise ValueError(f'Only {len(chosen)} eligible articles; requested {args.count}. No dataset exported.')
    annotations=[];pairs=[];source_samples=[];rule_counts=collections.Counter()
    for item in chosen:
        r=item['row'];edit=rng.choice(item['options']);sid=edit['sentence_id'];ss=item['sentences'];modified=ss.copy();modified[sid]=edit['edited_sentence'];a,b=item['spans'][sid]
        edited_text=item['text'][:a]+edit['edited_sentence']+item['text'][b:]
        assert [j for j,(x,y) in enumerate(zip(ss,modified)) if x!=y]==[sid]
        assert edited_text[:a]==item['text'][:a] and edited_text[a+len(edit['edited_sentence']):]==item['text'][b:]
        assert len(split_sentences(edited_text))==len(ss)
        uid=r['patient_uid'];rule_counts[edit['rule_id']]+=1
        annotation=dict(pair_id=uid,patient_uid=uid,PMID=r['PMID'],source_patient_id=r['patient_id'],source_row_number=item['row_number'],source_title=r['title'],source_url=f"https://pubmed.ncbi.nlm.nih.gov/{r['PMID']}/",source_text_hash=item['source_text_hash'],error_type='Diagnosis',generation_method='deterministic_diagnosis_substitution_v1',**edit,original_sentences=ss,edited_sentences=modified,rationale=f"The source asserts {edit['source_diagnosis']} in the edited sentence and independently in sentence(s) {', '.join(map(str,edit['supporting_sentence_ids']))}. The edit substitutes {edit['replacement_diagnosis']}. Review whether both assertions refer to the same lesion and diagnostic time point; repetition alone does not establish clinical correctness.",evidence_kind='repeated_source_diagnosis',source_sentence_char_span=[a,b],clean_case_review='pending',edit_review='pending',clinical_review='not_performed',approved_for_training=False,review_flags=['rule_based_candidate','repeated_diagnosis_shortcut','same_lesion_and_timepoint_unverified','source_cleanliness_unverified','automatic_sentence_boundaries','medec_overlap_not_checked'])
        annotations.append(annotation)
        for variant,sents,txt,label,loc in [('original',ss,item['text'],0,None),('edited',modified,edited_text,1,sid)]:
            pairs.append(dict(text_id=uid+'-'+variant,pair_id=uid,group_id=r['PMID'],variant=variant,text=txt,numbered_text='\n'.join(f'{j} {s}' for j,s in enumerate(sents)),sentences=sents,proposed_error_flag=label,proposed_error_sentence_id=loc,approved_for_training=False))
        source_samples.append(dict(**r,source_row_number=item['row_number']))
    for filename,records in [('candidate_annotations.jsonl',annotations),('candidate_pairs.jsonl',pairs),('sampled_cases.jsonl',source_samples)]:
        with (ROOT/filename).open('w') as f:
            for record in records:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    manifest=dict(source_file=str(SOURCE),source_size_bytes=SOURCE.stat().st_size,seed=SEED,sampling='Shuffle eligible cases with Python random.Random(42); select first 2000 distinct PMID groups. This is eligibility-conditioned, not a random sample of the full dataset.',counts=dict(counts),selected_cases=len(chosen),paired_records=len(pairs),distinct_articles=len(articles),category_counts={'Diagnosis':len(chosen)},rule_counts=dict(rule_counts),normalization='Literal backslash-n to space; CRLF to LF. Original source text retained in sampled_cases.jsonl.',independent_clinical_review=False,medec_overlap_check='not_performed',approved_for_training=0)
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (ROOT/'editing_rules.json').write_text(json.dumps(SWAPS,indent=2))
    print(f'Wrote {len(annotations)} candidate edits / {len(pairs)} paired records.',flush=True)

if __name__=='__main__':main()
