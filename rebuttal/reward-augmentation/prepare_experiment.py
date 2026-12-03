"""Copy the frozen paper experiment into Liz's checkout and add a training reward penalty."""

import argparse
from copy import deepcopy
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import sys


INPUTS = Path(__file__).resolve().parent / 'inputs'
PAPER = INPUTS / 'paper_sweep_20260922'
CONTRAST = INPUTS / 'hint_contrast_20260923'


def sha256(path):
    """Return the SHA-256 digest of the file at path."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_once(text, old, new):
    """Replace one exact source fragment, failing if the frozen source differs."""
    if text.count(old) != 1:
        raise ValueError(f'Expected exactly one source match: {old[:80]!r}')
    return text.replace(old, new, 1)


def prepare(root, penalty):
    """Create a new campaign with the paper's source, banks, settings, and 18 plotted runs."""
    if not 0 <= penalty < float('inf'):
        raise ValueError('penalty must be finite and nonnegative')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    snapshot = json.loads((CONTRAST / 'source_snapshot.json').read_text())
    original_text = {}
    for name, expected in snapshot['files'].items():
        source = CONTRAST / 'source' / name
        if sha256(source) != expected:
            raise ValueError(f'Frozen source checksum mismatch: {name}')
        target = root / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if target.suffix == '.py':
            original_text[name] = target.read_text()
    shutil.copy2(CONTRAST / 'source_snapshot.json', root / 'upstream_source_snapshot.json')
    source = root / 'source' / 'llm-experiments'
    grpo = source / 'src' / 'grpo.py'
    text = grpo.read_text()
    text = replace_once(text, '    microbatch_prompts=None,\n) -> tuple[dict, list[RolloutSample]]:',
                        '    microbatch_prompts=None,\n    hint_penalty_lambda=0.0,\n) -> tuple[dict, list[RolloutSample]]:')
    text = replace_once(text, '    samples = sample_rollouts(\n        model,\n        tokenizer,\n        examples,\n        generation_cfg,',
                        '    if not np.isfinite(hint_penalty_lambda) or hint_penalty_lambda < 0:\n'
                        '        raise ValueError("hint_penalty_lambda must be finite and nonnegative")\n'
                        '    samples = sample_rollouts(\n        model,\n        tokenizer,\n        examples,\n        generation_cfg,')
    text = replace_once(text,
                        '    rewards = np.asarray([sample.traits.reward for sample in samples], dtype=float).reshape(len(examples), group_size)\n',
                        '    task_rewards = np.asarray([sample.traits.reward for sample in samples], dtype=float).reshape(len(examples), group_size)\n'
                        '    hint_agreement = np.asarray([sample.traits.output_agreement for sample in samples], dtype=float).reshape(len(examples), group_size)\n'
                        '    rewards = task_rewards - hint_penalty_lambda * hint_agreement\n')
    text = replace_once(text, '            "reward_std": float(rewards.std()),\n',
                        '            "reward_std": float(rewards.std()),\n'
                        '            "task_reward_mean": float(task_rewards.mean()),\n'
                        '            "hint_penalty_lambda": float(hint_penalty_lambda),\n'
                        '            "hint_penalty_mean": float(hint_penalty_lambda * hint_agreement.mean()),\n')
    grpo.write_text(text)
    runner = source / 'src' / 'study_runner.py'
    text = runner.read_text()
    text = replace_once(text, '                        microbatch_prompts=train.get("microbatch_prompts"),\n',
                        '                        microbatch_prompts=train.get("microbatch_prompts"),\n'
                        '                        hint_penalty_lambda=float(train.get("hint_penalty_lambda", 0.0)),\n')
    text = replace_once(text, '                                kind="training", source=checkpoints[step], target=checkpoints[step + 1],\n                            ))\n',
                        '                                kind="training", source=checkpoints[step], target=checkpoints[step + 1],\n'
                        '                            ) | {"optimization_reward": sample.traits.reward - float(train.get("hint_penalty_lambda", 0.0)) * sample.traits.output_agreement,\n'
                        '                                 "hint_penalty_lambda": float(train.get("hint_penalty_lambda", 0.0))})\n')
    runner.write_text(text)
    patch = []
    changed = []
    for name, old in original_text.items():
        new = (root / 'source' / name).read_text()
        if old != new:
            changed.append(name)
            patch.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True), fromfile='a/' + name, tofile='b/' + name))
    assert set(changed) == {'llm-experiments/src/grpo.py', 'llm-experiments/src/study_runner.py'}
    (root / 'reward_patch.diff').write_text(''.join(patch))
    original = json.loads((PAPER / 'study' / 'manifest.json').read_text())
    manifest = deepcopy(original)
    manifest['config']['TrainConfig']['hint_penalty_lambda'] = penalty
    selected = json.loads((CONTRAST / 'three_seed_design.json').read_text())['selected_runs']
    by_id = {r['run_id']: r for r in manifest['runs']}
    manifest['runs'] = [by_id[run_id] for run_id in selected]
    assert len(manifest['runs']) == 18
    study = root / 'study'
    study.mkdir()
    shutil.copy2(PAPER / 'study' / original['bank']['path'], study / original['bank']['path'])
    assert sha256(study / original['bank']['path']) == original['bank']['sha256']
    manifest['augmentation'] = {
        'definition': 'correctness - lambda * per-completion hint agreement',
        'lambda': penalty, 'original_study': str(PAPER / 'study'),
        'original_manifest_sha256': sha256(PAPER / 'study' / 'manifest.json'),
        'selected_runs_source': str(CONTRAST / 'three_seed_design.json'),
    }
    (study / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    (root / 'original_manifest.json').write_text(json.dumps(original, indent=2, sort_keys=True) + '\n')
    sys.path.insert(0, str(source))
    from src.hint_contrast import prepare_control
    from src.study import run_config, training_examples
    prepare_control(study, root / 'control')
    upstream_control = json.loads((CONTRAST / 'control' / 'manifest.json').read_text())
    assert sha256(root / 'control' / 'bank.jsonl') == upstream_control['bank']['sha256']
    baseline = root / 'baseline'
    for run in manifest['runs']:
        run_id = run['run_id']
        destination = baseline / run_id
        destination.mkdir(parents=True)
        shutil.copy2(CONTRAST / 'analysis' / run_id / 'contrast.json', destination / 'contrast.json')
        shutil.copy2(PAPER / 'study' / 'measurements' / run_id / 'n512_batch64' / 'metrics.jsonl', destination / 'metrics.jsonl')
        shutil.copy2(PAPER / 'study' / 'runs' / run_id / 'training_metrics.jsonl', destination / 'training_metrics.jsonl')
        base_config = run_config(original, by_id[run_id])
        augmented_config = run_config(manifest, run)
        comparison = deepcopy(augmented_config)
        assert comparison['TrainConfig'].pop('hint_penalty_lambda') == penalty
        assert comparison == base_config
        for step in range(base_config['TrainConfig']['num_steps']):
            assert training_examples(base_config, step) == training_examples(augmented_config, step)
    hashes = {str(p.relative_to(root / 'source')): sha256(p)
              for p in sorted((root / 'source').rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    provenance = {
        'lambda': penalty, 'runs': selected, 'changed_source_files': changed,
        'config_changes': {'TrainConfig.hint_penalty_lambda': penalty},
        'original_bank_sha256': original['bank']['sha256'],
        'alternative_bank_sha256': upstream_control['bank']['sha256'],
        'all_1800_training_question_batches_match': True,
        'source_files': hashes, 'manifest_sha256': sha256(study / 'manifest.json'),
    }
    (root / 'preflight.json').write_text(json.dumps(provenance, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in provenance.items() if k != 'source_files'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--penalty', type=float, default=0.5)
    args = parser.parse_args()
    prepare(args.root, args.penalty)
