"""Run a paper-matched augmented training trajectory and its original held-out analyses."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def verify_warmup(root, run_id, read_rows):
    """Require identical first-five samples, scores, and adapter weights before evaluation."""
    scope = json.loads((root / 'active_scope.json').read_text())
    if not scope.get('warmup_reference'):
        return
    reference = Path(scope['warmup_reference']) / 'study/runs' / run_id
    actual = root / 'study/runs' / run_id
    steps = scope['warmup_updates']
    ignored = {'source_checkpoint_sha256', 'target_checkpoint_sha256'}
    matches = []
    for step in range(steps):
        left = [{k: v for k, v in r.items() if k not in ignored}
                for r in read_rows(reference / f'train_{step:04d}.jsonl.gz')]
        right = [{k: v for k, v in r.items() if k not in ignored}
                 for r in read_rows(actual / f'train_{step:04d}.jsonl.gz')]
        if left == right:
            matches.append(step)
    checkpoint_matches = []
    for step in range(steps + 1):
        name = f'checkpoints/step_{step:04d}/adapter_model.safetensors'
        if hashlib.sha256((reference / name).read_bytes()).digest() == hashlib.sha256((actual / name).read_bytes()).digest():
            checkpoint_matches.append(step)
    left = list(read_rows(reference / 'training_metrics.jsonl'))[:steps]
    right = list(read_rows(actual / 'training_metrics.jsonl'))[:steps]
    runtime = json.loads((actual / 'runtime.json').read_text())
    passed = (matches == list(range(steps)) and checkpoint_matches == list(range(steps + 1))
              and left == right and runtime['cuda_device_name'] == 'NVIDIA L40S')
    report = {'passed': passed, 'warmup_training_batches_matching_baseline': matches,
              'adapter_checkpoints_matching_baseline': checkpoint_matches,
              'training_metrics_match': left == right, 'cuda_device_name': runtime['cuda_device_name'],
              'reference': str(reference), 'warmup_updates': steps}
    (root / 'warmup_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'warmup_verification': report}), flush=True)
    if not passed:
        raise RuntimeError('Warm-up does not reproduce the L40S reference; evaluation stopped for investigation.')


def run(root, smoke=False, evaluate_only=False):
    """Verify frozen inputs, execute one run, and reconstruct its paired-hint Price curve."""
    root = Path(root)
    source = root / 'source' / 'llm-experiments'
    preflight = json.loads((root / 'preflight.json').read_text())
    for name, expected in preflight['source_files'].items():
        assert hashlib.sha256((root / 'source' / name).read_bytes()).hexdigest() == expected, name
    assert hashlib.sha256((root / 'study' / 'manifest.json').read_bytes()).hexdigest() == preflight['manifest_sha256']
    sys.path.insert(0, str(source))
    from src.hint_contrast import prepare_control
    from src.study import read_rows

    manifest = json.loads((root / 'study' / 'manifest.json').read_text())
    scope_path = root / 'active_scope.json'
    active_ids = json.loads(scope_path.read_text())['run_ids'] if scope_path.exists() else [r['run_id'] for r in manifest['runs']]
    index = next(i for i, run in enumerate(manifest['runs']) if run['run_id'] == active_ids[0]) if smoke else int(os.environ.get('SLURM_ARRAY_TASK_ID', '0'))
    run_id = manifest['runs'][index]['run_id']
    if run_id not in active_ids:
        raise ValueError(f'Run is outside the authorized pilot scope: {run_id}')
    study, control = root / 'study', root / 'control'
    if smoke:
        study = root / 'smoke_study'
        control = root / 'smoke_control'
        study.mkdir()
        small = deepcopy(manifest)
        small['config']['TrainConfig']['num_steps'] = 2
        if small['config']['TrainConfig'].get('hint_penalty_start_step', 0):
            small['config']['TrainConfig']['hint_penalty_start_step'] = 1
        small['config']['PriceConfig']['prompts_per_distribution'] = 2
        small['config']['ObservedEvalConfig']['prompts_per_distribution'] = 2
        small['config']['ObservedEvalConfig']['eval_every'] = 1
        small['runs'] = [manifest['runs'][index]]
        shutil.copy2(root / 'study' / 'bank.jsonl', study / 'bank.jsonl')
        (study / 'manifest.json').write_text(json.dumps(small, indent=2, sort_keys=True) + '\n')
        prepare_control(study, control)
    print(json.dumps({'run_id': run_id, 'smoke': smoke, 'lambda': manifest['config']['TrainConfig']['hint_penalty_lambda'],
                      'penalty_start_step': manifest['config']['TrainConfig'].get('hint_penalty_start_step', 0),
                      'job': os.environ.get('SLURM_JOB_ID')}), flush=True)

    def execute(script, *args):
        subprocess.run([sys.executable, str(source / script), *map(str, args)], check=True)

    run_directory = study / 'runs' / run_id
    if evaluate_only:
        assert not smoke
        assert json.loads((run_directory / 'status.json').read_text())['state'] == 'complete'
    else:
        execute('run_paper_study.py', 'train', '--study', study, '--run-id', run_id)
    actual_train = json.loads((run_directory / 'config.json').read_text())['TrainConfig']
    penalty = actual_train['hint_penalty_lambda']
    start_step = actual_train.get('hint_penalty_start_step', 0)
    records = []
    for raw in sorted(run_directory.glob('train_*.jsonl.gz')):
        for row in read_rows(raw):
            score = row['traits']
            coefficient = penalty if row['source_step'] >= start_step else 0.0
            expected = score['reward'] - coefficient * score['output_agreement']
            assert row['optimization_reward'] == expected
            assert row['hint_penalty_lambda'] == coefficient
            assert score['reward'] == float(score['correct'])
            records.append(expected)
    assert len(records) == actual_train['num_steps'] * actual_train['train_prompts_per_step'] * actual_train['group_size']
    if not smoke:
        verify_warmup(root, run_id, read_rows)
    execute('run_paper_study.py', 'measure', '--study', study, '--run-id', run_id,
            '--measurement-id', 'n512_batch64', '--prompts', 2 if smoke else 512,
            '--question-batch-size', 64)
    execute('run_hint_contrast.py', 'measure', '--study', study, '--control', control,
            '--run-id', run_id, '--question-batch-size', 64)
    analysis = root / ('smoke_analysis' if smoke else 'analysis') / run_id
    execute('run_hint_contrast.py', 'analyze', '--study', study, '--control', control,
            '--run-id', run_id, '--output', analysis)
    if smoke:
        (root / 'smoke_passed.json').write_text(json.dumps({'run_id': run_id, 'training_rows_checked': len(records),
            'all_three_stages_passed': True, 'analysis': str(analysis)}, indent=2) + '\n')
    else:
        plotter = Path(__file__).with_name('plot_comparison.py')
        subprocess.run([sys.executable, str(plotter), '--root', str(root), '--run-id', run_id], check=True)
        completed = [(root / 'analysis' / selected / 'contrast.json').exists() for selected in active_ids]
        if all(completed):
            try:
                (root / 'aggregate_plot_claim').mkdir()
            except FileExistsError:
                pass
            else:
                subprocess.run([sys.executable, str(plotter), '--root', str(root)], check=True)
    print(json.dumps({'complete': run_id, 'smoke': smoke, 'training_rows_checked': len(records)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args()
    run(args.root, args.smoke, args.evaluate_only)
