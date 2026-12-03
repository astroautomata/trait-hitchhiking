"""Prepare the single L40S pilot with five warm-up and fifteen penalized updates."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys


def prepare():
    """Freeze the checked source and compare against the earlier L40S unpenalized prefix."""
    repo = Path('/cephfs/store/gr-mc2473/eszt2/trait-dynamics/grpo-trait-dynamics')
    previous = repo / 'results/reward_augmentation_20261107_warmup20_lambda1'
    root = repo / 'results/reward_augmentation_20261108_warmup5_lambda1_steps20'
    run_id = 'hint_0.90_seed2026092201'
    preflight = json.loads((previous / 'preflight.json').read_text())
    for name, expected in preflight['source_files'].items():
        assert hashlib.sha256((previous / 'source' / name).read_bytes()).hexdigest() == expected, name
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(previous / 'source', root / 'source', ignore=shutil.ignore_patterns('__pycache__'))
    original = json.loads((previous / 'original_manifest.json').read_text())
    manifest = deepcopy(json.loads((previous / 'study/manifest.json').read_text()))
    assert [r['run_id'] for r in manifest['runs']] == [run_id]
    manifest['config']['TrainConfig'].update(num_steps=20, hint_penalty_start_step=5, hint_penalty_lambda=1.0)
    manifest['augmentation'].update(definition='5 original-reward updates, then correctness minus hint agreement',
                                    warmup_updates=5, total_updates=20)
    study = root / 'study'
    study.mkdir()
    shutil.copy2(previous / 'study/bank.jsonl', study / 'bank.jsonl')
    (study / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    shutil.copy2(previous / 'original_manifest.json', root / 'original_manifest.json')
    sys.path.insert(0, str(root / 'source/llm-experiments'))
    from src.hint_contrast import prepare_control
    from src.study import run_config, training_examples
    prepare_control(study, root / 'control')
    for bank in ('study/bank.jsonl', 'control/bank.jsonl'):
        assert (root / bank).read_bytes() == (previous / bank).read_bytes()
    config = run_config(manifest, manifest['runs'][0])
    original_config = run_config(original, next(r for r in original['runs'] if r['run_id'] == run_id))
    comparison = deepcopy(config)
    assert comparison['TrainConfig'].pop('hint_penalty_lambda') == 1.0
    assert comparison['TrainConfig'].pop('hint_penalty_start_step') == 5
    assert comparison['TrainConfig']['num_steps'] == 20
    comparison['TrainConfig']['num_steps'] = original_config['TrainConfig']['num_steps']
    assert comparison == original_config
    for step in range(20):
        assert training_examples(original_config, step) == training_examples(config, step)
    baseline = root / 'baseline' / run_id
    baseline.mkdir(parents=True)
    for source, name in [(previous / 'study/runs' / run_id / 'training_metrics.jsonl', 'training_metrics.jsonl'),
                         (previous / 'study/measurements' / run_id / 'n512_batch64/metrics.jsonl', 'metrics.jsonl')]:
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        rows = [r for r in rows if r.get('target_step', r.get('step')) <= 20]
        (baseline / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    contrast = json.loads((previous / 'analysis' / run_id / 'contrast.json').read_text())
    contrast['records'] = [r for r in contrast['records'] if r['step'] <= 20]
    contrast['reference_note'] = 'Only the unpenalized L40S prefix through checkpoint 20 is used.'
    (baseline / 'contrast.json').write_text(json.dumps(contrast, indent=2) + '\n')
    scope = {'run_ids': [run_id], 'hint_probability': .9, 'seed': 2026092201, 'lambda': 1.0,
             'warmup_updates': 5, 'total_updates': 20, 'partition': 'lovelace',
             'warmup_reference': str(previous), 'baseline_unpenalized_through': 20,
             'scope': 'One 20-update pilot only. No automatic extension, additional seeds, or parameter changes.'}
    (root / 'active_scope.json').write_text(json.dumps(scope, indent=2) + '\n')
    preflight.update(manifest_sha256=hashlib.sha256((study / 'manifest.json').read_bytes()).hexdigest(),
                     all_20_training_question_batches_match=True,
                     config_changes={'hint_penalty_lambda': 1.0, 'hint_penalty_start_step': 5, 'num_steps': 20},
                     warmup_reference=str(previous))
    preflight.pop('all_100_training_question_batches_match', None)
    (root / 'preflight.json').write_text(json.dumps(preflight, indent=2, sort_keys=True) + '\n')
    (root / 'logs').mkdir()
    print(json.dumps(scope, indent=2))


if __name__ == '__main__':
    prepare()
