"""Detection-only regression tests; no network or real model calls."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import dspy
from dspy.utils import DummyLM
from pipeline import binary_flag, detection_metric
from run import compile_program, evaluate, predict_detection, summarize_detection


class DetectionTests(unittest.TestCase):
    def test_detection_input_contains_no_gold_or_location(self):
        calls = []
        def detector(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(error_flag=False)
        retriever = SimpleNamespace(search=lambda note: [{'PMID': '1', 'text': 'evidence'}])
        result = predict_detection('note', detector, retriever)
        self.assertEqual(result['error_flag'], 0)
        self.assertEqual(set(calls[0]), {'note', 'evidence'})
        self.assertNotIn('corrected_sentence', result)
        self.assertNotIn('error_sentence_id', result)

    def test_no_retrieval_bypasses_search(self):
        def forbidden(*args):
            self.fail('Retrieval used in ablation')
        result = predict_detection('note', lambda **kw: SimpleNamespace(error_flag=True),
                                   SimpleNamespace(search=forbidden), True)
        self.assertEqual(result['retrieved'], [])

    def test_invalid_flags_are_failures(self):
        for value in ('false', 'true', None, 2):
            with self.assertRaises(ValueError):
                binary_flag(value)
            self.assertFalse(detection_metric(SimpleNamespace(error_flag=False), SimpleNamespace(error_flag=value)))

    def test_metrics_known_confusion_matrix(self):
        rows = [{'gold_error_flag': g, 'error_flag': p, 'status': 'ok'}
                for g, p in [(0, 0), (0, 0), (0, 1), (1, 0), (1, 1), (1, 1), (1, 1)]]
        m = summarize_detection(rows)
        self.assertEqual(m['confusion_matrix']['counts'], [[2, 1, 0], [1, 3, 0]])
        self.assertAlmostEqual(m['error_flag_accuracy'], 5/7)
        self.assertEqual(m['precision'], .75)
        self.assertEqual(m['recall'], .75)
        self.assertEqual(m['f1'], .75)
        self.assertAlmostEqual(m['macro_f1'], (.75 + 2/3)/2)

    def test_failure_not_reported_as_negative_or_hidden(self):
        rows = [{'gold_error_flag': 0, 'error_flag': 0, 'status': 'ok'},
                {'gold_error_flag': 1, 'error_flag': -1, 'status': 'failed'}]
        m = summarize_detection(rows)
        self.assertEqual(m['error_flag_accuracy'], .5)
        self.assertEqual(m['confusion_matrix']['counts'], [[1, 0, 0], [0, 0, 1]])
        self.assertIsNone(m['f1'])
        self.assertEqual(m['completed_only']['n'], 1)

    def test_detection_only_compile_and_evaluation(self):
        # Minimal data deliberately lacks sentences, reference corrections and locations.
        # Fail immediately if either correction or localization is constructed.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{'text_id': 'a', 'text': 'First fixture.', 'error_flag': False},
                    {'text_id': 'b', 'text': 'Second fixture.', 'error_flag': True}]
            for split in ('train', 'validation'):
                (root / f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            (root / 'data_manifest.json').write_text('{}')
            args = argparse.Namespace(data=str(root), out=str(root/'compiled'), model='fixture/model',
                k=3, no_retrieval=True, temperature=1., max_tokens=4096, api_base=None,
                train_limit=None, val_limit=None, demos=1, candidates=1, with_detector=False,
                detector_only=True, command='compile')
            def compiler(module, train, validation, metric, *args):
                self.assertEqual({x.error_flag for x in train}, {False, True})
                self.assertEqual(set(train[0].inputs().keys()), {'note', 'evidence'})
                return module
            with patch('run.configure'), patch('run.Retriever'), \
                 patch('pipeline.Correction', side_effect=AssertionError('Correction constructed')), \
                 patch('pipeline.Locate', side_effect=AssertionError('Localization constructed')), \
                 patch('pipeline.compile_module', side_effect=compiler):
                compile_program(args)
                self.assertFalse((root/'compiled'/'correction.json').exists())
                self.assertTrue((root/'compiled'/'detector.json').exists())
                manifest = json.loads((root/'compiled'/'manifest.json').read_text())
                self.assertEqual(set(manifest['detector_train_ids']), {'a', 'b'})
                args.command='evaluate'
                args.compiled=str(root/'compiled')
                args.out=str(root/'evaluated')
                args.mode='detection'
                args.split='validation'
                args.limit=None
                args.final_test=False
                lm = DummyLM([{'reasoning': 'fixture', 'error_flag': True, 'suspect_claim': 'fixture'},
                              {'reasoning': 'fixture', 'error_flag': False, 'suspect_claim': 'NA'}])
                with dspy.context(lm=lm):
                    evaluate(args)
            result = json.loads((root/'evaluated'/'metrics.json').read_text())
            self.assertEqual(result['n'], 2)
            self.assertEqual(result['failed'], 0)
            self.assertEqual(result['error_flag_accuracy'], 1)
            predictions = [json.loads(s) for s in (root/'evaluated'/'predictions.jsonl').read_text().splitlines()]
            self.assertTrue(all('reference' not in r and 'corrected_sentence' not in r for r in predictions))


if __name__ == '__main__':
    unittest.main()
