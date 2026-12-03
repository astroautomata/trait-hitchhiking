"""Prepare one paper-matched run with 20 correctness-only updates before a unit hint penalty."""

from copy import deepcopy
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import sys


def prepare():
    """Copy the checked pilot source and banks, changing only the penalty schedule."""
    repo = Path('/cephfs/store/gr-mc2473/eszt2/trait-dynamics/grpo-trait-dynamics')
    previous = repo / 'results/reward_augmentation_20261107_lambda05'
    root = repo / 'results/reward_augmentation_20261107_warmup20_lambda1'
    run_id = 'hint_0.90_seed2026092201'
    old_preflight = json.loads((previous / 'preflight.json').read_text())
    for name, expected in old_preflight['source_files'].items():
        assert hashlib.sha256((previous / 'source' / name).read_bytes()).hexdigest() == expected, name
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(previous / 'source', root / 'source', ignore=shutil.ignore_patterns('__pycache__'))
    source = root / 'source/llm-experiments'
    path = source / 'src/study_runner.py'
    before = path.read_text()
    text = before
    replacements = [
        ('                for step in range(train["num_steps"]):\n',
         '                for step in range(train["num_steps"]):\n'
         '                    penalty = float(train.get("hint_penalty_lambda", 0.0)) if step >= train.get("hint_penalty_start_step", 0) else 0.0\n'),
        ('                        hint_penalty_lambda=float(train.get("hint_penalty_lambda", 0.0)),\n',
         '                        hint_penalty_lambda=penalty,\n'),
        ('                            ) | {"optimization_reward": sample.traits.reward - float(train.get("hint_penalty_lambda", 0.0)) * sample.traits.output_agreement,\n'
         '                                 "hint_penalty_lambda": float(train.get("hint_penalty_lambda", 0.0))})\n',
         '                            ) | {"optimization_reward": sample.traits.reward - penalty * sample.traits.output_agreement,\n'
         '                                 "hint_penalty_lambda": penalty})\n'),
    ]
    for old, new in replacements:
        assert text.count(old) == 1, old
        text = text.replace(old, new, 1)
    path.write_text(text)
    (root / 'schedule_patch.diff').write_text(''.join(difflib.unified_diff(before.splitlines(True), text.splitlines(True),
        fromfile='a/src/study_runner.py', tofile='b/src/study_runner.py')))
    original = json.loads((previous / 'original_manifest.json').read_text())
    manifest = deepcopy(original)
    manifest['runs'] = [r for r in original['runs'] if r['run_id'] == run_id]
    assert len(manifest['runs']) == 1
    manifest['config']['TrainConfig'].update(hint_penalty_lambda=1.0, hint_penalty_start_step=20)
    manifest['augmentation'] = {'definition': '20 original-reward updates, then correctness minus hint agreement',
        'lambda': 1.0, 'warmup_updates': 20, 'same_optimizer_across_switch': True,
        'original_manifest_sha256': hashlib.sha256((previous / 'original_manifest.json').read_bytes()).hexdigest()}
    study = root / 'study'
    study.mkdir()
    shutil.copy2(previous / 'study/bank.jsonl', study / 'bank.jsonl')
    (study / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    shutil.copy2(previous / 'original_manifest.json', root / 'original_manifest.json')
    sys.path.insert(0, str(source))
    from src.hint_contrast import prepare_control
    from src.study import run_config, training_examples
    prepare_control(study, root / 'control')
    for bank in ('study/bank.jsonl', 'control/bank.jsonl'):
        assert (root / bank).read_bytes() == (previous / bank).read_bytes()
    augmented_config = run_config(manifest, manifest['runs'][0])
    original_run = next(r for r in original['runs'] if r['run_id'] == run_id)
    original_config = run_config(original, original_run)
    comparison = deepcopy(augmented_config)
    assert comparison['TrainConfig'].pop('hint_penalty_lambda') == 1.0
    assert comparison['TrainConfig'].pop('hint_penalty_start_step') == 20
    assert comparison == original_config
    for step in range(100):
        assert training_examples(original_config, step) == training_examples(augmented_config, step)
    (root / 'baseline').mkdir()
    shutil.copytree(previous / 'baseline' / run_id, root / 'baseline' / run_id)
    scope = {'run_ids': [run_id], 'hint_probability': .9, 'seed': 2026092201,
        'lambda': 1.0, 'warmup_updates': 20, 'total_updates': 100,
        'scope': 'One pilot only; no further runs or parameter changes without Liz requesting them.'}
    (root / 'active_scope.json').write_text(json.dumps(scope, indent=2) + '\n')
    hashes = {str(p.relative_to(root / 'source')): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((root / 'source').rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    preflight = {'source_files': hashes, 'manifest_sha256': hashlib.sha256((study / 'manifest.json').read_bytes()).hexdigest(),
                 'all_100_training_question_batches_match': True, 'evaluation_banks_match_previous_pilot': True,
                 'config_changes': {'hint_penalty_lambda': 1.0, 'hint_penalty_start_step': 20}, 'run_ids': [run_id]}
    (root / 'preflight.json').write_text(json.dumps(preflight, indent=2, sort_keys=True) + '\n')
    (root / 'logs').mkdir()
    print(json.dumps(scope, indent=2))


if __name__ == '__main__':
    prepare()
