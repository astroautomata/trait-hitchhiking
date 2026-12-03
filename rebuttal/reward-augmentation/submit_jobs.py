"""Submit one GPU pipeline check and one 90%-hint pilot gated on its success."""

import argparse
import json
from pathlib import Path
import subprocess


def submit(warmup=False, early=False):
    """Record the validation job and the first paper seed at 90% hint accuracy."""
    repo = Path('/cephfs/store/gr-mc2473/eszt2/trait-dynamics/grpo-trait-dynamics')
    campaign = ('reward_augmentation_20261108_warmup5_lambda1_steps20' if early else
                'reward_augmentation_20261107_warmup20_lambda1' if warmup else 'reward_augmentation_20261107_lambda05')
    root = repo / 'results' / campaign
    script = repo / 'rebuttal/reward-augmentation/job.sh'
    submission = root / 'submission.json'
    if submission.exists():
        raise FileExistsError(submission)
    partition = 'lovelace' if warmup or early else 'ampere'
    common = ['sbatch', '--parsable', '--account=gr-mc2473', f'--partition={partition}', '--qos=normal',
              '--gres=gpu:1', '--cpus-per-task=4', '--mem=64G']

    def sbatch(*args):
        output = subprocess.check_output(common + list(args), text=True).strip()
        job = output.split(';')[0]
        if not job.isdigit():
            raise ValueError(f'Unexpected submission result: {output}')
        return job

    if warmup or early:
        scope = json.loads((root / 'active_scope.json').read_text())
        assert scope['total_updates'] == (20 if early else 100)
        assert scope['warmup_updates'] == (5 if early else 20)
        job = sbatch('--time=01:00:00' if early else '--time=03:00:00',
                      '--job-name=traits-warmup5-lambda1' if early else '--job-name=traits-warmup20-lambda1',
                      f'--output={root}/logs/run-%j.log', '--export=ALL',
                      str(script), 'warmup', str(root))
        record = {'job_id': job, 'lambda': 1.0, 'warmup_updates': scope['warmup_updates'], 'total_updates': scope['total_updates'],
                  'run_count': 1, 'run_id': 'hint_0.90_seed2026092201', 'partition': partition,
                  'gpus_per_task': 1, 'cpus_per_task': 4, 'memory': '64G',
                  'validation_in_same_allocation': True}
        submission.write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(record, indent=2))
        return

    smoke = sbatch('--time=00:20:00', '--job-name=traits-reward-check',
                   f'--output={root}/logs/smoke-%j.log', str(script), 'smoke')
    record = {'smoke_job': smoke, 'lambda': .5, 'partition': 'ampere', 'gpus_per_task': 1,
              'cpus_per_task': 4, 'memory': '64G', 'run_count': 1, 'concurrency': 1}
    submission.write_text(json.dumps(record, indent=2) + '\n')
    sweep = sbatch('--time=03:00:00', '--job-name=traits-reward-lambda05', '--array=12',
                   f'--dependency=afterok:{smoke}', f'--output={root}/logs/run-%A_%a.log', str(script), 'run')
    record['sweep_job'] = sweep
    record['sweep_dependency'] = f'afterok:{smoke}'
    submission.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--warmup', action='store_true')
    parser.add_argument('--early', action='store_true')
    args = parser.parse_args()
    submit(args.warmup, args.early)
