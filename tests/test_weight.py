import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Import the real implementation without prepare/__init__.py's unrelated GPU dependencies.
SPEC = importlib.util.spec_from_file_location('dro_weight', ROOT / 'src/prepare/weight.py')
weight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(weight)
from src.instruction import generation_instruction, rank_instruction


class WeightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.candidates = [f'Document {number}' for number in range(1, 21)]

    def sample(self, sample_id, doc_ids, loss, query_id='q', top_k=5, candidates=None):
        candidates = candidates if candidates is not None else self.candidates
        sample = {
            'query_id': query_id, 'sample_id': sample_id,
            'question': f'Question {query_id}', 'candidate': candidates,
            'text': ' > '.join(f'[{doc_id}]' for doc_id in doc_ids),
        }
        docs = [candidates[doc_id - 1] for doc_id in doc_ids[:top_k] if 1 <= doc_id <= len(candidates)]
        reward = {
            'query_id': query_id, 'sample_id': sample_id,
            'prompt': generation_instruction(sample['question'], docs),
            'response': 'Answer', 'log_probs': loss,
        }
        return reward, sample

    def run_weight(self, pairs, top_k=5, include_top_k=True):
        reward_file, sample_file = self.folder / 'rewards.json', self.folder / 'samples.json'
        reward_file.write_text(json.dumps([pair[0] for pair in pairs]))
        sample_file.write_text(json.dumps([pair[1] for pair in pairs]))
        args = SimpleNamespace(permutation_reward_file=str(reward_file),
                               permutation_file=str(sample_file), output_folder=str(self.folder))
        if include_top_k:
            args.top_k = top_k
        for path in self.folder.glob('train.*.json'):
            path.unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            weight._re_weighted(args)
        gen = json.loads(next(self.folder.glob('train.gen.*.json')).read_text())
        rank = json.loads(next(self.folder.glob('train.rank.*.json')).read_text())
        return gen, rank

    def test_all_candidates_receive_score_dependent_weights(self):
        pairs = [self.sample(0, [1, 2, 3, 4, 5], 9.0), self.sample(1, [6, 7, 8, 9, 10], 0.1)]
        gen, rank = self.run_weight(pairs)
        self.assertEqual(len(gen), 2)
        expected = math.exp(-8.9) / (1 + math.exp(-8.9))
        self.assertAlmostEqual(gen[0]['probs'], expected)
        self.assertAlmostEqual(gen[1]['probs'], 1 - expected)
        self.assertEqual([row['probs'] for row in gen], [row['probs'] for row in rank])
        pairs[0][0]['log_probs'], pairs[1][0]['log_probs'] = 0.1, 9.0
        changed, _ = self.run_weight(pairs)
        self.assertAlmostEqual(changed[0]['probs'], gen[1]['probs'])
        self.assertGreater(changed[0]['probs'], gen[0]['probs'])

    def test_filtering_first_sample_preserves_rest_and_normalizes_per_query(self):
        pairs = [
            self.sample(0, [0, 2, 3, 4, 5], 0.01),
            self.sample(1, [1, 2, 3, 4, 5], 2.0),
            self.sample(2, [6, 7, 8, 9, 10], 3.0),
            self.sample(0, [1, 2, 3, 4, 5], 7.0, query_id='other'),
        ]
        gen, _ = self.run_weight(pairs)
        self.assertEqual([(row['query_id'], row['sample_id']) for row in gen], [('q', 1), ('q', 2), ('other', 0)])
        self.assertAlmostEqual(sum(row['probs'] for row in gen if row['query_id'] == 'q'), 1.0)
        self.assertEqual(gen[-1]['probs'], 1.0)

    def test_full_permutation_is_kept_and_reward_uses_its_top_k(self):
        doc_ids = list(range(20, 0, -1))
        pair = self.sample(7, doc_ids, 0.1)
        gen, rank = self.run_weight([pair], include_top_k=False)
        self.assertEqual(rank[0]['response'], pair[1]['text'])
        self.assertEqual(len(re.findall(r'\[\d+\]', rank[0]['response'])), 20)
        self.assertEqual(gen[0]['prompt'], generation_instruction('Question q', self.candidates[::-1][:5]))
        self.assertEqual(gen[0]['sample_id'], 7)

    def test_selector_prompt_matches_sampling_numbering(self):
        pair = self.sample(0, [5, 4, 3, 2, 1], 0.1)
        _, rank = self.run_weight([pair])
        self.assertEqual(rank[0]['prompt'], rank_instruction('Question q', self.candidates))
        self.assertEqual(len(re.findall(r'^\[\d+\] ', rank[0]['prompt'], re.MULTILINE)), 20)

    def test_configurable_top_k_and_small_complete_candidate_set(self):
        gen, rank = self.run_weight([self.sample(0, [2, 1], 0.1, top_k=2)], top_k=2)
        self.assertEqual(rank[0]['response'], '[2] > [1]')
        self.assertEqual(gen[0]['probs'], 1.0)
        small = ['Only A', 'Only B', 'Only C']
        _, rank = self.run_weight([self.sample(0, [3, 2, 1], 0.1, candidates=small)])
        self.assertEqual(rank[0]['response'], '[3] > [2] > [1]')

    def test_repeated_draws_preserve_empirical_frequency(self):
        pairs = [self.sample(i, [1, 2, 3, 4, 5], 1.0) for i in range(7)]
        pairs[1][1]['text'] = '[1]>[2] >  [3]>[4]>[5]'
        pairs.append(self.sample(7, [6, 7, 8, 9, 10], 1.0))
        gen, rank = self.run_weight(pairs)

        for rows in (gen, rank):
            self.assertEqual([row['sample_id'] for row in rows], list(range(8)))
            self.assertEqual([row['probs'] for row in rows], [1 / 8] * 8)
            self.assertAlmostEqual(sum(row['probs'] for row in rows[:7]), 7 / 8)
            self.assertAlmostEqual(rows[7]['probs'], 1 / 8)
        self.assertEqual(rank[0]['response'], rank[1]['response'])

    def test_repeated_draws_keep_score_weights_and_query_boundaries(self):
        pairs = [
            self.sample(0, [1, 2, 3, 4, 5], 1000.0),
            self.sample(1, [1, 2, 3, 4, 5], 1000.0),
            self.sample(2, [6, 7, 8, 9, 10], 1000.0 + math.log(2)),
            self.sample(3, [0, 2, 3, 4, 5], 0.0),
            self.sample(0, [1, 2, 3, 4, 5], 2.0, query_id='other'),
            self.sample(1, [1, 2, 3, 4, 5], 2.0, query_id='other'),
        ]
        gen, rank = self.run_weight(pairs)

        for rows in (gen, rank):
            self.assertEqual(
                [(row['query_id'], row['sample_id']) for row in rows],
                [('q', 0), ('q', 1), ('q', 2), ('other', 0), ('other', 1)],
            )
            # Scores are in a 2:2:1 ratio, including both draws of the first rank.
            for row, expected in zip(rows, [0.4, 0.4, 0.2, 0.5, 0.5]):
                self.assertAlmostEqual(row['probs'], expected)
            for query_id in ('q', 'other'):
                self.assertAlmostEqual(sum(row['probs'] for row in rows if row['query_id'] == query_id), 1.0)

    def test_malformed_rank_and_nonfinite_score_do_not_receive_weight(self):
        pairs = [
            self.sample(0, [1, 2, 3, 4, 4], 0.0),
            self.sample(1, [21, 2, 3, 4, 5], 0.0),
            self.sample(2, [1, 2, 3, 4, 5, 6], 0.0),
            self.sample(3, [1, 2, 3, 4, 5], float('nan')),
            self.sample(4, [1, 2, 3, 4, 5], 1000.0),
        ]
        gen, _ = self.run_weight(pairs)
        self.assertEqual([row['sample_id'] for row in gen], [4])
        self.assertEqual(gen[0]['probs'], 1.0)

    def test_all_invalid_query_is_skipped(self):
        gen, rank = self.run_weight([self.sample(0, [], 1.0)])
        self.assertEqual((gen, rank), ([], []))

    def test_wrong_top_k_reward_fails_with_sample_identity(self):
        pair = self.sample(13, list(range(1, 21)), 0.1)
        with self.assertRaisesRegex(ValueError, r"query_id='q', sample_id=13, top_k=3"):
            self.run_weight([pair], top_k=3)

    def test_misaligned_reward_files_fail(self):
        pair = self.sample(0, [1, 2, 3, 4, 5], 0.1)
        pair[0]['sample_id'] = 99
        with self.assertRaisesRegex(ValueError, 'query_id/sample_id'):
            self.run_weight([pair])

    def test_cli_exposes_top_k(self):
        with patch.object(sys, 'argv', ['weight', '--top_k', '3']), patch.object(weight, '_re_weighted') as run:
            weight.re_weighted()
        self.assertEqual(run.call_args.args[0].top_k, 3)


if __name__ == '__main__':
    unittest.main()
