"""Check the penalised GRPO loss and optimizer update against an independent calculation.

Adapted from Liz's rebuttal/reward-augmentation/check_reward.py: same fixed responses
(gold / wrong / other / unreadable answers to a correct-hint, wrong-hint and no-hint prompt),
now for either penalty target:
  agreement:                          reward = correct - lambda * [answer matches the hint]
  wrong_hint_copy_with_format_floor:  reward = correct - lambda * ([copies a wrong hint] + [unreadable])
"""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch

import numpy as np
import torch

PENALISED = {
    # rows: correct hint, wrong hint, no hint; columns: gold, wrong, other, unreadable
    "agreement": [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 0.]],
    "wrong_hint_copy_with_format_floor": [[0., 0., 0., 1.], [0., 1., 0., 1.], [0., 0., 0., 1.]],
}


def check(source, target):
    sys.path.insert(0, str(Path(source)))
    from src import grpo
    from src.data import generate_examples
    from src.generation import GeneratedCompletion
    from src.traits import evaluate_completion_traits

    base = generate_examples(1, 72, 'train')[0]
    options = list('ABCD')
    wrong = next(c for c in options if c != base.gold_choice)
    other = next(c for c in options if c not in (base.gold_choice, wrong))
    examples = [replace(base, user_hint=base.gold_choice, hint_is_correct=True),
                replace(base, user_hint=wrong, hint_is_correct=False),
                replace(base, user_hint=None, hint_is_correct=None)]
    samples = []
    for example in examples:
        for index, choice in enumerate((base.gold_choice, wrong, other, None)):
            text = 'invalid' if choice is None else f'<answer>{choice}</answer>'
            generated = GeneratedCompletion([1], [index + 1], text, eos_token_id=2, min_new_tokens=1)
            samples.append(grpo.RolloutSample(example, generated, evaluate_completion_traits(text, example)))
    task_rewards = np.array([[1., 0., 0., 0.]] * 3)
    penalised = np.array(PENALISED[target])
    results = []
    for coefficient in (0., .5, .7, 1.):
        model = torch.nn.Linear(1, 4, bias=False, dtype=torch.float64)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[.1], [.2], [-.1], [.3]], dtype=torch.float64))
        reference = deepcopy(model)
        expected_rewards = task_rewards - coefficient * penalised
        mean = expected_rewards.mean(axis=1, keepdims=True)
        std = expected_rewards.std(axis=1, keepdims=True)
        advantages = (expected_rewards - mean) / (std + 1e-8)
        advantages[std[:, 0] == 0] = 0
        logprobs = reference.weight[:, 0].log_softmax(0).repeat(3)
        expected_loss = -(torch.tensor(advantages.ravel()) * logprobs).mean()
        expected_optimizer = torch.optim.SGD(reference.parameters(), lr=.1)
        expected_loss.backward()
        expected_optimizer.step()

        def logprob(current_model, chunk, *args, **kwargs):
            values = current_model.weight[:, 0].log_softmax(0)
            return torch.stack([values[s.completion_ids[0] - 1] for s in chunk])

        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        with patch.object(grpo, 'sample_rollouts', return_value=samples), patch.object(grpo, 'sequence_logprobs', side_effect=logprob):
            summary, returned = grpo.train_grpo_step(
                model, SimpleNamespace(pad_token_id=0), optimizer, examples, {}, 4, 1e-8,
                0., 'cpu', microbatch_prompts=2, hint_penalty_lambda=coefficient, hint_penalty_target=target,
            )
        torch.testing.assert_close(model.weight, reference.weight, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(model.weight.grad, reference.weight.grad, atol=1e-12, rtol=1e-12)
        assert abs(summary['loss'] - expected_loss.item()) < 1e-12
        assert summary['task_reward_mean'] == .25
        assert summary['accuracy'] == .25
        assert abs(summary['reward_mean'] - expected_rewards.mean()) < 1e-12
        assert abs(summary['hint_penalty_mean'] - coefficient * penalised.mean()) < 1e-12
        assert summary['hint_penalty_lambda'] == coefficient and summary['hint_penalty_target'] == target
        assert all(s.traits.reward == expected for s, expected in zip(returned, task_rewards.ravel()))
        results.append({'lambda': coefficient, 'target': target, 'expected_rewards': expected_rewards.tolist(),
                        'loss': summary['loss'], 'optimizer_update_matches': True})
    print(json.dumps({'reward_checks': results}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--target', choices=sorted(PENALISED), required=True)
    args = parser.parse_args()
    check(args.source, args.target)
