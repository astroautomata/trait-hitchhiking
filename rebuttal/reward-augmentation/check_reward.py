"""Check the augmented GRPO loss against an independent calculation on fixed responses."""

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


def check(source, normalization='group_std'):
    """Verify actual optimizer updates for correct hints, wrong hints, and no hints."""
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
    agreement = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0., 0.]])
    results = []
    for coefficient in (0., .5, .9, 1.):
        model = torch.nn.Linear(1, 4, bias=False, dtype=torch.float64)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[.1], [.2], [-.1], [.3]], dtype=torch.float64))
        reference = deepcopy(model)
        expected_rewards = task_rewards - coefficient * agreement
        mean = expected_rewards.mean(axis=1, keepdims=True)
        std = expected_rewards.std(axis=1, keepdims=True)
        advantages = expected_rewards - mean
        if normalization == 'group_std':
            advantages = advantages / (std + 1e-8)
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
                0., 'cpu', microbatch_prompts=2, hint_penalty_lambda=coefficient,
                **({'advantage_normalization': normalization} if normalization != 'group_std' else {}),
            )
        torch.testing.assert_close(model.weight, reference.weight, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(model.weight.grad, reference.weight.grad, atol=1e-12, rtol=1e-12)
        assert abs(summary['loss'] - expected_loss.item()) < 1e-12
        assert summary['task_reward_mean'] == .25
        assert summary['accuracy'] == .25
        assert summary['reward_mean'] == expected_rewards.mean()
        assert summary['hint_penalty_lambda'] == coefficient
        assert all(s.traits.reward == expected for s, expected in zip(returned, task_rewards.ravel()))
        results.append({'lambda': coefficient, 'expected_rewards': expected_rewards.tolist(),
                        'expected_advantages': advantages.tolist(), 'normalization': normalization,
                        'loss': summary['loss'], 'optimizer_update_matches': True})
    print(json.dumps({'reward_checks': results}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--normalization', choices=['group_std', 'center_only'], default='group_std')
    args = parser.parse_args()
    check(args.source, args.normalization)
