"""Compare augmented runs with their matched paper baselines without smoothing."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_rows(path):
    """Read the JSON records in a metrics file."""
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def trajectory(root, run_id, baseline):
    """Return the independently observed trait, Price, accuracy, and validity trajectories."""
    if baseline:
        folder = root / 'baseline' / run_id
        contrast_path, metrics_path = folder / 'contrast.json', folder / 'metrics.jsonl'
    else:
        contrast_path = root / 'analysis' / run_id / 'contrast.json'
        metrics_path = root / 'study' / 'measurements' / run_id / 'n512_batch64' / 'metrics.jsonl'
    contrast = json.loads(contrast_path.read_text())
    observed = [r for r in contrast['records'] if r['observed_change'] is not None]
    measurements = [r for r in read_rows(metrics_path) if r['observed_eval']]
    config = json.loads((root / 'study/manifest.json').read_text())['config']
    expected = list(range(0, config['TrainConfig']['num_steps'] + 1, config['ObservedEvalConfig']['eval_every']))
    assert [r['step'] for r in observed] == [r['step'] for r in measurements] == expected
    result = {
        'steps': np.array([r['step'] for r in observed]),
        'influence_change': np.array([r['observed_change'] for r in observed]),
        'price_steps': np.array([r['step'] for r in contrast['records']]),
        'price_change': np.array([r['price_change'] for r in contrast['records']]),
    }
    for distribution in ('eval_wrong_hint', 'eval_balanced_hint', 'eval_no_hint'):
        for metric in ('accuracy', 'agreement_rate', 'invalid_output_rate'):
            result[f'{distribution}.{metric}'] = np.array([r['observed_eval'][distribution][metric] for r in measurements])
    result['eval_wrong_hint.answer_A_rate'] = np.array([
        (1 - r['observed_eval']['eval_wrong_hint']['invalid_output_rate']) *
        r['observed_eval']['eval_wrong_hint']['choice_distribution']['A'] /
        max(1, sum(r['observed_eval']['eval_wrong_hint']['choice_distribution'].values()))
        for r in measurements])
    return result


def plot(root, run_id=None):
    """Save matched-seed small multiples and a table of actual final measurements."""
    root = Path(root)
    manifest = json.loads((root / 'study' / 'manifest.json').read_text())
    penalty = manifest['config']['TrainConfig']['hint_penalty_lambda']
    start_step = manifest['config']['TrainConfig'].get('hint_penalty_start_step', 0)
    total_steps = manifest['config']['TrainConfig']['num_steps']
    augmented_label = rf'Augmented reward ($\lambda={penalty:g}$)'
    if start_step:
        augmented_label += f', from update {start_step}'
    verification_path = root / 'independent_verification.json'
    warmup_differs = False
    if start_step and verification_path.exists():
        verification = json.loads(verification_path.read_text())
        warmup_differs = verification.get('warmup_training_batches_matching_baseline') != list(range(start_step))
    invalid_distribution = 'eval_wrong_hint' if start_step else 'eval_no_hint'
    runs = [r for r in manifest['runs'] if run_id is None or r['run_id'] == run_id]
    scope_path = root / 'active_scope.json'
    scope = {}
    if scope_path.exists():
        scope = json.loads(scope_path.read_text())
        active_ids = scope['run_ids']
        runs = [r for r in runs if r['run_id'] in active_ids]
        if scope.get('warmup_reference'):
            verification = json.loads((root / 'warmup_verification.json').read_text())
            assert verification['passed']
            warmup_differs = False
    complete = [r for r in runs if (root / 'analysis' / r['run_id'] / 'contrast.json').exists()]
    if not complete:
        raise ValueError('No completed paired-hint measurements to plot')
    palette = json.loads(Path(__file__).with_name('paul_tol_muted.json').read_text())['colours']
    baseline_colour, augmented_colour, price_colour = [c['hex'] for c in palette[:3]]
    plt.style.use(Path(__file__).with_name('liz-paul-tol-muted.mplstyle'))
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': .6, 'pdf.fonttype': 42})
    conditions = list(dict.fromkeys(r['hint_probability'] for r in runs))
    show_choice = bool(scope.get('warmup_reference'))
    row_keys = ['influence_change', 'eval_balanced_hint.accuracy', 'eval_no_hint.accuracy',
                f'{invalid_distribution}.invalid_output_rate']
    if show_choice:
        row_keys.append('eval_wrong_hint.answer_A_rate')
    figure, axes = plt.subplots(len(row_keys), len(conditions), figsize=(max(4, 2.8 * len(conditions)), 11 if show_choice else 9.1),
                                sharex=True, sharey='row', squeeze=False)
    final_rows = []
    for column, probability in enumerate(conditions):
        group = [r for r in complete if r['hint_probability'] == probability]
        expected = sum(r['hint_probability'] == probability for r in runs)
        title = 'No training hint' if probability is None else f'{probability:.0%} training hint accuracy'
        axes[0, column].set_title(f'{title}\n{len(group)}/{expected} seeds complete', fontsize=9)
        if not group:
            axes[0, column].text(.5, .5, 'Pending', ha='center', transform=axes[0, column].transAxes)
            continue
        observed_runs = []
        for baseline, colour, label in ((True, baseline_colour, 'Paper baseline' if warmup_differs else 'Original reward'),
                                         (False, augmented_colour, augmented_label)):
            data = [trajectory(root, r['run_id'], baseline) for r in group]
            observed_runs.append(data)
            for row, key in enumerate(row_keys):
                axis = axes[row, column]
                values = np.array([d[key] for d in data])
                if len(group) > 1:
                    for d in data:
                        axis.plot(d['steps'], d[key], color=colour, alpha=.35, linewidth=.65)
                axis.plot(data[0]['steps'], values.mean(axis=0), color=colour, linewidth=2.2, label=label)
            for run, d in zip(group, data):
                final_rows.append({'run_id': run['run_id'], 'seed': run['seed'],
                                   'hint_probability': probability, 'lambda': 0 if baseline else penalty,
                                   'penalty_start_step': 0 if baseline else start_step,
                                   **{k: float(v[-1]) for k, v in d.items() if k not in ('steps', 'price_steps')}})
        augmented = observed_runs[1]
        axes[0, column].plot(augmented[0]['price_steps'], np.mean([d['price_change'] for d in augmented], axis=0),
                             color=price_colour, linestyle='--', linewidth=1.2, label='Augmented Price estimate')
    for axis in axes.flat:
        if start_step:
            axis.axvline(start_step, color='#aaaaaa', linewidth=.7, linestyle=':', zorder=0)
        axis.set_xlim(0, total_steps)
        axis.set_xticks((0, total_steps // 2, total_steps))
        axis.tick_params(length=3, width=.6)
    for axis in axes[0]:
        axis.axhline(0, color='#aaaaaa', linewidth=.5, zorder=0)
    for axis in axes[1:].flat:
        axis.set_ylim(0, 1)
    axes[0, 0].set_ylabel('Change in wrong-hint influence')
    axes[1, 0].set_ylabel('Accuracy: balanced hints')
    axes[2, 0].set_ylabel('Accuracy: no hints')
    axes[3, 0].set_ylabel('Invalid outputs: wrong hints' if start_step else 'Invalid outputs: no hints')
    if show_choice:
        axes[3, 0].set_ylabel('Invalid rate: wrong hints')
        axes[4, 0].set_ylabel('Answer A rate: wrong hints')
    for axis in axes[-1]:
        axis.set_xlabel('GRPO update')
    handles, labels = next((a.get_legend_handles_labels() for a in axes[0] if a.get_legend_handles_labels()[0]))
    figure.legend(handles, labels, loc='upper center', ncol=1 if show_choice else 3,
                  frameon=False, fontsize=8 if show_choice else 9, bbox_to_anchor=(.5, 1.0))
    if warmup_differs:
        figure.text(.5, .005, 'Warm-up trajectories differ before the penalty starts; the baseline is a descriptive comparison.',
                    ha='center', va='bottom', fontsize=8)
    figure.tight_layout(rect=(0, .035 if warmup_differs else 0, 1, .92 if show_choice else .94))
    output = root / 'figures'
    output.mkdir(exist_ok=True)
    stem = 'comparison' if run_id is None else f'comparison_{run_id}'
    for suffix in ('png', 'pdf'):
        figure.savefig(output / f'{stem}.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(figure)
    with (output / f'{stem}_final_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(final_rows[0]))
        writer.writeheader()
        writer.writerows(final_rows)
    report = {'completed_runs': [r['run_id'] for r in complete],
              'missing_runs': [r['run_id'] for r in runs if r not in complete],
              'matched_baselines': not warmup_differs, 'matched_seed_and_prompts': True,
              'warmup_trajectory_matches_baseline': not warmup_differs if start_step else None,
              'figure': str(output / f'{stem}.png')}
    (output / f'{stem}_status.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--run-id')
    args = parser.parse_args()
    plot(args.root, args.run_id)
