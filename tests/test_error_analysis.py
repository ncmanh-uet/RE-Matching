import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'model'))

from error_analysis import FEWREL_M15_LOG, FEWREL_M15_SPLITS, build_split_records, update_error_log


class ErrorAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.relations = [f'P{i}' for i in range(1, 16)]
        self.hard = {'token': ['Hà', 'Nội'], 'h': {'pos': [0, 1]}, 't': {'pos': [1, 2]}, 'relation': 'P1'}
        self.intermittent = dict(self.hard, relation='P2')
        self.varying = dict(self.hard, relation='P3')

    def records(self, split, seed=42, dataset_sha256='dataset-hash'):
        rows = [self.hard, self.intermittent, self.varying]
        ids = [4, 10, 12]
        predictions = [[1, 1, 0], [1, 0, 1], [1, 1, 0]]
        if split != 'ori':
            # This split has another row with identical text and labels at a different global index.
            rows = [self.hard, *rows]
            ids = [3, *ids]
            predictions = [[2, *values] for values in predictions]
        epochs = [dict(epoch=i, precision=f1, recall=f1, f1=f1, predictions=values)
                  for i, (f1, values) in enumerate(zip([0.5, 0.8, 0.7], predictions, strict=True), 1)]
        return build_split_records(split, seed, dataset_sha256, 'final-ckpt', self.relations, rows, ids, epochs)

    def test_summary_and_sample_records(self):
        summary, persistent, varying = self.records('ori')
        self.assertEqual(summary['num_wrong_all_epochs'], 2)
        self.assertEqual(summary['num_wrong_best_epoch'], 3)
        self.assertEqual(summary['best_epoch'], 2)
        self.assertEqual(summary['last_epoch'], 3)
        self.assertEqual(summary['last_epoch_metrics']['f1'], 0.7)
        self.assertEqual(summary['confused_pairs_all_epochs_prediction_source'], 'best_epoch')
        self.assertEqual(summary['confused_pairs_all_epochs'], [
            {'gold_relation': 'P1', 'pred_relation': 'P2', 'count': 1},
            {'gold_relation': 'P3', 'pred_relation': 'P2', 'count': 1},
        ])
        self.assertEqual(summary['per_relation_stats']['P2']['wrong_best_epoch_rate'], 1.0)
        self.assertEqual(summary['per_relation_stats']['P2']['wrong_all_epochs_rate'], 0.0)
        self.assertEqual(persistent['marked_sentence'], '[HEAD] Hà [/HEAD] [TAIL] Nội [/TAIL]')
        self.assertEqual((persistent['head_entity'], persistent['tail_entity']), ('Hà', 'Nội'))
        self.assertEqual((persistent['sample_id'], persistent['sample_idx']), (4, 0))
        self.assertTrue(persistent['consistent_wrong_prediction'])
        self.assertFalse(varying['consistent_wrong_prediction'])
        self.assertEqual(varying['predictions_by_epoch'], {'1': 'P1', '2': 'P2', '3': 'P1'})
        self.assertEqual(varying['pred_at_best_epoch'], 'P2')

    def test_update_split_and_aggregate(self):
        (ROOT / 'outputs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / 'outputs') as tmp:
            path = Path(tmp) / FEWREL_M15_LOG
            update_error_log(path, self.records('ori'))
            update_error_log(path, self.records('40'))
            update_error_log(path, self.records('40', seed=99))
            original = path.read_bytes()
            rows = [json.loads(line) for line in original.splitlines()]
            summaries = [r for r in rows if r['record_type'] == 'seed_summary']
            self.assertEqual([(r['split'], r['train_seed']) for r in summaries], [('ori', 42), ('40', 99)])

            aggregate = rows[-1]
            self.assertEqual(aggregate['record_type'], 'm_summary')
            self.assertEqual(aggregate['num_completed_splits'], 2)
            self.assertFalse(aggregate['complete'])
            self.assertEqual(aggregate['total_hard_error_samples'], 5)
            self.assertEqual(aggregate['per_relation_stats']['P1']['wrong_all_epochs_count'], 3)
            self.assertEqual(aggregate['confused_relation_pairs_all_epochs'][0]['splits'], ['ori', '40'])
            repeated = aggregate['repeated_hard_errors_across_splits']
            self.assertEqual([r['sample_id'] for r in repeated], [4, 12])
            self.assertEqual([r['sample_idx'] for r in repeated[0]['occurrences']], [0, 1])

            with self.assertRaisesRegex(ValueError, 'different error log path'):
                update_error_log(path, self.records('41', dataset_sha256='another-dataset'))
            self.assertEqual(path.read_bytes(), original)

            for split in FEWREL_M15_SPLITS[2:]:
                update_error_log(path, self.records(split))
            final = json.loads(path.read_text(encoding='utf-8').splitlines()[-1])
            self.assertTrue(final['complete'])
            self.assertEqual(final['completed_splits'], list(FEWREL_M15_SPLITS))

    def test_reject_predictions_without_one_label_per_test_sample(self):
        epoch = dict(epoch=1, precision=0.0, recall=0.0, f1=0.0, predictions=[1, 1])
        with self.assertRaisesRegex(ValueError, 'Invalid predictions'):
            build_split_records('ori', 42, 'dataset-hash', 'final-ckpt', self.relations, [self.hard], [4], [epoch])
