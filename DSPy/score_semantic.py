"""Optional BERTScore/BLEURT-20 scoring of existing predictions (no LLM calls).

Use a separate Python environment compatible with PyTorch and TensorFlow.
Install bert-score and https://github.com/google-research/bleurt and supply the
downloaded BLEURT-20 checkpoint. Official comparability requires matching the
shared task's evaluator settings; this script reports every setting explicitly.
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions')
    p.add_argument('--bleurt-checkpoint', required=True)
    p.add_argument('--bert-model', default='microsoft/deberta-xlarge-mnli')
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    from bert_score import score
    from bleurt import score as bleurt_score
    from rouge_score.rouge_scorer import RougeScorer
    rows = [json.loads(s) for s in Path(args.predictions).read_text(encoding="utf-8").splitlines()]
    valid = [i for i, r in enumerate(rows)
             if r['gold_error_flag'] and r['error_flag'] == 1 and r['status'] == 'ok']
    metrics = [[0.0, 0.0, 0.0] for _ in rows]
    bert_hash = None
    if valid:
        refs = [rows[i]['reference'] for i in valid]
        preds = [rows[i]['corrected_sentence'] for i in valid]
        (_, _, f1), bert_hash = score(preds, refs, model_type=args.bert_model, lang='en',
            device=args.device, batch_size=args.batch_size, return_hash=True, rescale_with_baseline=False)
        bleurt = bleurt_score.BleurtScorer(args.bleurt_checkpoint).score(
            references=refs, candidates=preds, batch_size=args.batch_size)
        rouge = RougeScorer(['rouge1'], use_stemmer=True)
        for j, i in enumerate(valid):
            metrics[i] = [rouge.score(refs[j], preds[j])['rouge1'].fmeasure, float(f1[j]), float(bleurt[j])]
    errors = [i for i, r in enumerate(rows) if r['gold_error_flag']]
    def averages(indices, values):
        return [sum(values[i][j] for i in indices) / len(indices) for j in range(3)] if indices else None
    error_scores = averages(errors, metrics)
    composite = [m if r['gold_error_flag'] else
                 [float(r['status'] == 'ok' and r['error_flag'] == 0)] * 3
                 for r, m in zip(rows, metrics)]
    composite_scores = averages(list(range(len(rows))), composite)
    output = {'settings': vars(args), 'bertscore_hash': bert_hash, 'n': len(rows),
              'n_gold_errors': len(errors), 'metric_order': ['rouge1', 'bertscore_f1', 'bleurt20'],
              'error_case_scores': error_scores, 'composite_scores': composite_scores,
              'aggregate_error_cases': sum(error_scores) / 3 if error_scores else None,
              'aggregate_composite': sum(composite_scores) / 3 if composite_scores else None,
              'official_settings_verified': False,
              'note': 'Raw semantic scores; confirm model/rescaling/tokenization against official evaluator.'}
    Path(args.out).write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
