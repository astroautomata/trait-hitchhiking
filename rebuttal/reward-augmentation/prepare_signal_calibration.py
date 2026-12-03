"""Freeze a capability calibration and optional mean-centered reward implementation."""

import argparse
import difflib
import hashlib
import json
from pathlib import Path
import shutil


def prepare(repo, source=None):
    """Copy the verified source, changing normalization and its runner configuration."""
    previous = repo / 'results/reward_augmentation_20261108_warmup5_lambda1_steps20'
    root = repo / 'results/reward_calibration_20261108'
    source = source or previous / 'source/llm-experiments'
    old = json.loads((previous / 'preflight.json').read_text())
    for name, expected in old['source_files'].items():
        assert hashlib.sha256((source / Path(name).relative_to('llm-experiments')).read_bytes()).hexdigest() == expected, name
    root.mkdir(parents=True, exist_ok=False)
    target = root / 'source/llm-experiments'
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__'))
    replacements = {
        'src/grpo.py': [
            ('def compute_group_advantages(rewards: np.ndarray, eps: float) -> np.ndarray:',
             'def compute_group_advantages(rewards: np.ndarray, eps: float, normalization="group_std") -> np.ndarray:'),
            ('    mean = rewards.mean(axis=1, keepdims=True)\n',
             '    mean = rewards.mean(axis=1, keepdims=True)\n'
             '    if normalization == "center_only":\n'
             '        return rewards - mean\n'
             '    if normalization != "group_std":\n'
             '        raise ValueError(f"Unknown advantage normalization: {normalization}")\n'),
            ('    hint_penalty_lambda=0.0,\n', '    hint_penalty_lambda=0.0,\n    advantage_normalization="group_std",\n'),
            ('    advantages = compute_group_advantages(rewards, eps=eps).reshape(-1)',
             '    advantages = compute_group_advantages(rewards, eps=eps, normalization=advantage_normalization).reshape(-1)'),
            ('            "hint_penalty_mean": float(hint_penalty_lambda * hint_agreement.mean()),',
             '            "hint_penalty_mean": float(hint_penalty_lambda * hint_agreement.mean()),\n'
             '            "advantage_normalization": advantage_normalization,\n'
             '            "nonzero_advantage_groups": int(np.any(advantages.reshape(len(examples), group_size) != 0, axis=1).sum()),\n'
             '            "mean_absolute_advantage": float(np.abs(advantages).mean()),'),
        ],
        'src/study_runner.py': [
            ('                        hint_penalty_lambda=penalty,\n',
             '                        hint_penalty_lambda=penalty,\n'
             '                        advantage_normalization=train.get("advantage_normalization", "group_std"),\n'),
        ],
    }
    patches = []
    for name, edits in replacements.items():
        path = target / name
        before = after = path.read_text()
        for old_text, new_text in edits:
            assert after.count(old_text) == 1, (name, old_text)
            after = after.replace(old_text, new_text)
        path.write_text(after)
        patches.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True), fromfile='a/' + name, tofile='b/' + name))
    (root / 'normalization.patch').write_text(''.join(patches))
    shutil.copy2(previous / 'study/runs/hint_0.90_seed2026092201/config.json', root / 'base_config.json')
    shutil.copy2(previous / 'study/bank.jsonl', root / 'paper_bank.jsonl')
    scope = {'tasks': ['no-hint capability calibration', 'center-only normalization validation'],
             'model': 'Qwen/Qwen2.5-0.5B-Instruct', 'partition': 'lovelace',
             'development_questions': 128, 'confirmation_questions': 256,
             'development_seed': 2026110801, 'confirmation_seed': 2026110802,
             'candidate_prompt': 'four worked examples, balanced answer letters; 128 new tokens',
             'difficulty_order': ['medium', 'easy'],
             'acceptance': {'accuracy_min': .50, 'valid_rate_min': .95, 'per_gold_letter_accuracy_min': .35},
             'normalization': 'center_only: reward minus within-question mean, common fixed scale 1',
             'scope': 'One calibration allocation. Confirm at most one candidate. Easy is a fallback only if medium development fails. No mitigation training or additional model downloads in this job.'}
    (root / 'active_scope.json').write_text(json.dumps(scope, indent=2) + '\n')
    (root / 'tools').mkdir()
    for name in ['check_reward.py', 'calibrate_capability.py', 'calibration_job.sh']:
        shutil.copy2(Path(__file__).with_name(name), root / 'tools' / name)
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(target.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    for name in ['base_config.json', 'paper_bank.jsonl', 'active_scope.json']:
        hashes[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    for path in (root / 'tools').iterdir():
        hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / 'preflight.json').write_text(json.dumps({'sha256': hashes, 'source_changes': list(replacements)}, indent=2) + '\n')
    (root / 'logs').mkdir()
    print(json.dumps(scope, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    prepare(args.repo, args.source)
