import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.instruction import generation_instruction, rank_instruction


def _rank_input(example):
    return rank_instruction(example['question'], example['candidate'])


def _valid_rank(text, candidate_count, top_k):
    # Keep duplicate and negative IDs visible so malformed permutations are rejected.
    rank = [int(value) for value in re.findall(r'-?[0-9]+', text)]
    if not candidate_count or len(rank) not in {min(top_k, candidate_count), candidate_count}:
        return None
    if len(set(rank)) != len(rank) or any(not 1 <= doc_id <= candidate_count for doc_id in rank):
        return None
    return rank


def _re_weighted(args):
    top_k = getattr(args, 'top_k', 5)
    if top_k <= 0:
        raise ValueError('top_k must be positive')
    with open(args.permutation_reward_file) as handle:
        gen = json.load(handle)
    with open(args.permutation_file) as handle:
        rank = json.load(handle)
    if len(gen) != len(rank):
        raise ValueError('Permutation and reward files must contain the same number of samples')

    data = defaultdict(list)
    for reward, sample in zip(gen, rank):
        if (reward['query_id'], reward['sample_id']) != (sample['query_id'], sample['sample_id']):
            raise ValueError('Permutation and reward query_id/sample_id do not match')
        data[sample['query_id']].append((reward, sample))

    gen_data, rank_data = [], []
    discarded = 0
    for query_id, examples in data.items():
        samples, seen = [], set()
        for reward, sample in examples:
            doc_ids = _valid_rank(sample['text'], len(sample['candidate']), top_k)
            loss = float(reward['log_probs'])
            if doc_ids is None or not np.isfinite(loss):
                discarded += 1
                continue

            docs = [sample['candidate'][doc_id - 1] for doc_id in doc_ids[:top_k]]
            expected_prompt = generation_instruction(sample['question'], docs)
            if reward['prompt'] != expected_prompt:
                raise ValueError(
                    f'Generator reward prompt does not match the selected documents for '
                    f'query_id={query_id!r}, sample_id={sample["sample_id"]!r}, top_k={top_k}. '
                    'Use the top_k used when scoring these samples or regenerate the reward file.'
                )

            # Whitespace/formatting variants of the same permutation are one candidate.
            key = (tuple(sample['candidate']), tuple(doc_ids))
            if key in seen:
                continue
            seen.add(key)
            samples.append((reward, sample, doc_ids, loss))

        if not samples:
            continue
        # Preserve the original exp(-mean CE) weighting, over all valid unique samples.
        posterior = -np.array([sample[3] for sample in samples], dtype=np.float64)
        posterior_probs = np.exp(posterior - np.max(posterior))
        posterior_probs /= np.sum(posterior_probs)

        for (reward, sample, doc_ids, _), probability in zip(samples, posterior_probs):
            metadata = {
                'sample_id': sample['sample_id'],
                'query_id': query_id,
                'probs': float(probability),
            }
            gen_data.append({'prompt': reward['prompt'], 'response': reward['response'], **metadata})
            # Keep a complete sampled permutation complete. Its reward is conditioned on
            # the same top-k prefix; a sampled top-k-only response stays top-k-only.
            rank_data.append({
                'prompt': _rank_input(sample),
                'response': ' > '.join(f'[{doc_id}]' for doc_id in doc_ids),
                **metadata,
            })

    output_folder = Path(args.output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    for name, examples in [('gen', gen_data), ('rank', rank_data)]:
        path = output_folder / f'train.{name}.{len(examples)}.sample=all.json'
        with path.open('w') as handle:
            json.dump(examples, handle, indent=4)
        print(path)
    print(f'Kept {len(gen_data)} samples; discarded {discarded} invalid samples')


def re_weighted():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_folder", type=str)
    parser.add_argument("--permutation_reward_file", type=str)
    parser.add_argument("--permutation_file", type=str)
    parser.add_argument('--top_k', type=int, default=5,
                        help='Number of selected documents used to produce the generator rewards')
    args = parser.parse_args()
    _re_weighted(args)
