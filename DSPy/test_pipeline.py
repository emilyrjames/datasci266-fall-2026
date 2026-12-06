"""Offline invariants; synthetic fixtures are not model performance results."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from data_retrieval import Retriever, build_index, sentences, validate_row
from run import predict_one, summarize


class PipelineTests(unittest.TestCase):
    def test_numbered_boundaries_preserve_decimals(self):
        self.assertEqual(sentences('0 | Temperature 38.5 C.\n1 | Dr. Smith examined her.'),
                         ['Temperature 38.5 C.', 'Dr. Smith examined her.'])
        with self.assertRaises(ValueError):
            sentences('1 | Wrong indexing.')

    def test_invalid_gold_location_fails(self):
        with self.assertRaises(ValueError):
            validate_row(dict(text_id='x', text='A. B.', sentences='0 | A.\n1 | B.',
                error_flag=True, error_sentence_id=0, error_sentence='B.', corrected_sentence='C.'))

    def test_pipeline_needs_no_gold_fields_and_replaces_correct_occurrence(self):
        row = {'text': 'A.  B.\nA.', 'sentence_list': ['A.', 'B.', 'A.']}
        correction = lambda **kw: SimpleNamespace(corrected_sentence='C.')
        detector = lambda **kw: SimpleNamespace(error_flag=True, suspect_claim='A')
        locator = lambda **kw: SimpleNamespace(error_sentence_id=2)
        retriever = SimpleNamespace(search=lambda text: [])
        result = predict_one(row, correction, detector, locator, retriever, 'pipeline')
        self.assertEqual(result['corrected_text'], 'A.  B.\nC.')

    def test_clean_note_skips_correction(self):
        def forbidden(**kwargs):
            self.fail('Clean note reached localization or correction')
        detector = lambda **kw: SimpleNamespace(error_flag=False)
        result = predict_one({'text': 'A.', 'sentence_list': ['A.']}, forbidden,
            detector, forbidden, SimpleNamespace(search=lambda text: []), 'pipeline')
        self.assertEqual(result['corrected_sentence'], 'NA')
        self.assertEqual(result['corrected_text'], 'A.')

    def test_oracle_subsentence_preserves_other_claim(self):
        row = {'text': 'Workup completed. Wrong product given.',
               'sentence_list': ['Workup completed. Wrong product given.'],
               'error_sentence_id': 0, 'target_sentence': 'Wrong product given.'}
        result = predict_one(row, lambda **kw: SimpleNamespace(corrected_sentence='Correct product given.'),
            None, None, SimpleNamespace(search=lambda text: []), 'oracle')
        self.assertEqual(result['corrected_text'], 'Workup completed. Correct product given.')

    def test_overlap_excludes_whole_article(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with (path / 'pmc.csv').open('w') as f:
                writer = csv.DictWriter(f, fieldnames=['patient_uid', 'PMID', 'patient'])
                writer.writeheader()
                writer.writerows([
                    dict(patient_uid='a', PMID='1', patient='fever cough pneumonia'),
                    dict(patient_uid='b', PMID='1', patient='unrelated patient fractured ankle'),
                    dict(patient_uid='c', PMID='2', patient='rash skin dermatitis itching'),
                ])
            manifest = build_index(path / 'pmc.csv', [{'text_id': 'heldout',
                'text': 'fever cough pneumonia'}], path / 'idx')
            self.assertEqual(manifest['excluded_pmids'], ['1'])
            retriever = Retriever(path / 'idx')
            self.assertEqual({d['PMID'] for d in retriever.data['docs']}, {'2'})
            self.assertEqual(retriever.search('rash')[0]['patient_uid'], 'c')
            self.assertEqual(retriever.search('zzzzunknown'), [])

    def test_failed_predictions_remain_in_denominator(self):
        rows = [dict(gold_error_flag=1, gold_error_sentence_id=0, reference='A dog.',
                     error_type='diagnosis', error_flag=1, error_sentence_id=0,
                     corrected_sentence='A dog.', status='ok'),
                dict(gold_error_flag=1, gold_error_sentence_id=0, reference='A dog.',
                     error_type='diagnosis', error_flag=-1, error_sentence_id=-2,
                     corrected_sentence='', status='failed')]
        metrics = summarize(rows, 'pipeline')
        self.assertEqual(metrics['rougeL_error_cases'], 0.5)
        self.assertEqual(metrics['error_flag_accuracy'], 0.5)

    def test_dspy_modules_with_fake_lm(self):
        import dspy
        from dspy.utils import DummyLM
        from pipeline import Correction
        lm = DummyLM([{'reasoning': 'fixture', 'claim': 'old'},
                      {'reasoning': 'fixture', 'replacement_claim': 'new'},
                      {'reasoning': 'fixture', 'corrected_sentence': 'Corrected fixture.'}])
        with dspy.context(lm=lm):
            self.assertEqual(Correction()(note='A.', error_sentence='A.', evidence='none').corrected_sentence,
                             'Corrected fixture.')

    def test_optimizer_and_saved_program_with_fake_lm(self):
        import dspy
        from dspy.utils import DummyLM
        from pipeline import compile_module, correction_metric
        train = [dspy.Example(note='training fixture', corrected_sentence='Expected sentence.').with_inputs('note')]
        val = [dspy.Example(note='validation fixture', corrected_sentence='Expected sentence.').with_inputs('note')]
        lm = DummyLM([{'corrected_sentence': 'Expected sentence.'}] * 100)
        with dspy.context(lm=lm), TemporaryDirectory() as tmp:
            program = compile_module(dspy.Predict('note -> corrected_sentence'), train, val,
                                     correction_metric, demos=1, candidates=1)
            path = str(Path(tmp) / 'compiled.json')
            program.save(path)
            restored = dspy.Predict('note -> corrected_sentence')
            restored.load(path)
            self.assertEqual(restored(note='inference fixture').corrected_sentence, 'Expected sentence.')


if __name__ == '__main__':
    unittest.main()
