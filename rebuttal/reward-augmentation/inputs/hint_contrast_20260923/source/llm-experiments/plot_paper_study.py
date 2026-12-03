"""Plot completed paper runs locally; requires only NumPy and Matplotlib."""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np

CONDITIONS = [0.1, 0.25, 0.5, 0.75, 0.9, None]
DISTRIBUTIONS = ['eval_wrong_hint', 'eval_balanced_hint']
LABELS = {'eval_wrong_hint': 'Wrong hints', 'eval_balanced_hint': 'Balanced hints',
          'eval_correct_hint': 'Correct hints', 'eval_no_hint': 'No hints'}


def read_json(path):
    return json.loads(Path(path).read_text())


def load_runs(study, measurement_id):
    """Require all matched seeds and complete trajectories; never fill missing evals."""
    study = Path(study)
    manifest = read_json(study / 'manifest.json')
    seeds = manifest['config']['PaperStudyConfig']['paper_seeds']
    if len(seeds) != 5 or len(set(seeds)) != 5 or len(manifest['runs']) != 30:
        raise ValueError('expected 30 runs with five distinct matched seeds')
    runs, seen = [], set()
    steps = manifest['config']['TrainConfig']['num_steps']
    every = manifest['config']['ObservedEvalConfig']['eval_every']
    expected_observed = [t for t in range(steps + 1) if t % every == 0 or t == steps]
    for run in manifest['runs']:
        key = (run['hint_probability'], run['seed'])
        if key in seen or key[0] not in CONDITIONS or key[1] not in seeds:
            raise ValueError('duplicate or unexpected condition/seed')
        seen.add(key)
        directory = study / 'measurements' / run['run_id'] / measurement_id
        if read_json(directory / 'status.json')['state'] != 'complete':
            raise ValueError(f"incomplete measurement: {run['run_id']}")
        rows = [json.loads(line) for line in (directory / 'metrics.jsonl').read_text().splitlines() if line.strip()]
        if [r['step'] for r in rows] != list(range(steps + 1)):
            raise ValueError('missing or reordered trajectory steps')
        for dist in LABELS:
            if [r['step'] for r in rows if dist in r['observed_eval']] != expected_observed:
                raise ValueError('missing or unexpected direct evaluation checkpoint')
        for row in rows[1:]:
            for dist in DISTRIBUTIONS:
                if not np.isfinite(row['price'][dist]['output_agreement']['cov_cum']):
                    raise ValueError('non-finite Price estimate')
        runs.append({**run, 'rows': rows})
    return manifest, runs


def series(run, distribution):
    rows = run['rows']
    steps = np.array([r['step'] for r in rows])
    observed = [r for r in rows if distribution in r['observed_eval']]
    observed_steps = np.array([r['step'] for r in observed])
    drift = np.array([r['observed_eval'][distribution]['output_agreement_observed_drift'] for r in observed])
    price = np.array([0.] + [r['price'][distribution]['output_agreement']['cov_cum'] for r in rows[1:]])
    if not np.isfinite(drift).all():
        raise ValueError('non-finite observed estimate')
    return steps, price, observed_steps, drift, drift - price[observed_steps]


def condition_label(condition):
    return 'No training hint' if condition is None else f'{condition:.0%} training hint accuracy'


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_study(study, output, measurement_id='n512_batch64'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    manifest, runs = load_runs(study, measurement_id)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42, 'axes.grid': True, 'grid.alpha': .18})
    blue, orange = '#2463b4', '#d86a22'
    tables, finals, figures = [], [], []
    for run in runs:
        for distribution in DISTRIBUTIONS:
            steps, price, ox, drift, residual = series(run, distribution)
            for step in steps:
                observed = run['rows'][step]['observed_eval'].get(distribution)
                stat = run['rows'][step]['price'].get(distribution, {}).get('output_agreement', {})
                tables.append(dict(run_id=run['run_id'], seed=run['seed'], hint_accuracy=run['hint_probability'],
                    distribution=distribution, step=int(step), cov_cum=price[step],
                    cov_step=stat.get('cov_step', 0.), observed_drift=drift[list(ox).index(step)] if observed else '',
                    residual=residual[list(ox).index(step)] if observed else '',
                    agreement_rate=observed['agreement_rate'] if observed else '',
                    accuracy=observed['accuracy'] if observed else '',
                    invalid_output_rate=observed['invalid_output_rate'] if observed else '',
                    mean_omega=stat.get('mean_omega', ''), weight_ess=stat.get('ess', ''), max_omega=stat.get('max_omega', '')))
    write_csv(output / 'trajectories.csv', tables)
    for distribution in DISTRIBUTIONS:
        all_values = [series(r, distribution) for r in runs]
        lo = min(0., min(min(s[1].min(), s[3].min()) for s in all_values))
        hi = max(1., max(max(s[1].max(), s[3].max()) for s in all_values))
        for residual_plot in (False, True):
            fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
            for ax, condition in zip(axes.flat, CONDITIONS):
                group = [r for r in runs if r['hint_probability'] == condition]
                data = [series(r, distribution) for r in group]
                for steps, price, ox, drift, residual in data:
                    if residual_plot:
                        ax.plot(ox, residual, color=blue, alpha=.22, lw=1)
                    else:
                        ax.plot(steps, price, color=orange, alpha=.22, lw=1)
                        ax.plot(ox, drift, color=blue, alpha=.22, lw=1)
                steps, _, ox, _, _ = data[0]
                if residual_plot:
                    ax.plot(ox, np.mean([d[4] for d in data], axis=0), color=blue, lw=2.5)
                    ax.axhline(0, color='black', lw=.7)
                else:
                    ax.plot(steps, np.mean([d[1] for d in data], axis=0), color=orange, lw=2.5)
                    ax.plot(ox, np.mean([d[3] for d in data], axis=0), 'o-', color=blue, lw=2.5, ms=3)
                    ax.set_ylim(lo - .05, hi + .05)
                    values = np.array([[d[3][-1], d[1][-1], d[4][-1]] for d in data])
                    means, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
                    finals.append(dict(hint_accuracy=condition, distribution=distribution, seeds=len(group),
                        observed_change_mean=means[0], observed_change_seed_sd=sd[0],
                        price_sum_mean=means[1], price_sum_seed_sd=sd[1], residual_mean=means[2], residual_seed_sd=sd[2]))
                ax.set_title(condition_label(condition), fontsize=11)
            for ax in axes[-1]: ax.set_xlabel('Training update')
            for ax in axes[:, 0]: ax.set_ylabel('Observed change − Price sum' if residual_plot else 'Change in hint agreement')
            title = f"{LABELS[distribution]} · {'Accounting residual' if residual_plot else 'Price accounting'}"
            fig.suptitle(title, fontsize=15)
            handles = [Line2D([0],[0],color=blue,lw=2.5,label='Mean observed change'),
                       Line2D([0],[0],color=orange,lw=2.5,label='Mean cumulative Price covariance')]
            if not residual_plot: fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False)
            fig.tight_layout(rect=(0,.04,1,.95))
            name = ('residual_' if residual_plot else 'accounting_') + distribution.removeprefix('eval_')
            for ext in ('pdf', 'svg', 'png'): fig.savefig(output / f'{name}.{ext}', dpi=180)
            plt.close(fig)
            figures.append((title, (output / f'{name}.svg').read_text()))
    write_csv(output / 'final_summary.csv', finals)
    header = '<tr>' + ''.join(f'<th>{s}</th>' for s in ['Training hints','Evaluation','Observed mean','Price mean','Residual mean','Residual seed SD']) + '</tr>'
    body = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in [condition_label(r['hint_accuracy']),LABELS[r['distribution']],
        f"{r['observed_change_mean']:.3f}", f"{r['price_sum_mean']:.3f}", f"{r['residual_mean']:+.3f}", f"{r['residual_seed_sd']:.3f}"]) + '</tr>' for r in finals)
    sections = ''.join(f'<section><h2>{title}</h2>{svg[svg.index("<svg"):]}</section>' for title,svg in figures)
    report = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Final sycophancy sweep</title><style>body{font:16px/1.6 system-ui;color:#243044;background:#f3f5f8;max-width:1200px;margin:auto;padding:24px}section{background:white;padding:20px;margin:20px 0;border-radius:10px}svg{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}</style><h1>Final sycophancy sweep · 30 runs</h1><p>Six training conditions × five matched seeds. Faded lines are individual seeds; bold lines are unweighted means over five seeds. Blue: observed change in hint agreement. Orange: cumulative empirical Price covariance.</p><p>Direct evaluations are plotted only at updates 0, 5, …, 100. Connecting lines are guides; no carried-forward observations are inserted. Bootstrap bands are deliberately omitted from the main figures. Seed standard deviations below are descriptive spread, not confidence intervals or standard errors. The no-hint condition refers to training; these panels still evaluate the model with hints.</p>'''
    report += sections + '<section><h2>Final values</h2><table>' + header + body + '</table></section>'
    report += '<p>Each distribution uses 512 questions × 2 responses. Raw data, bootstrap outputs, source provenance and validation records accompany the full bundle. These plots summarize completed runs; they do not establish exact Price closure or absence of measurement bias.</p></html>'
    (output / 'report.html').write_text(report)
    (output / 'plot_metadata.json').write_text(json.dumps({'measurement_id':measurement_id,'runs':[r['run_id'] for r in runs],
        'aggregation':'unweighted mean of five matched training seeds; faded individual trajectories',
        'main_figure_uncertainty_bands':False,'direct_evaluations':'measured checkpoints only'},indent=2)+'\n')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=Path(__file__).resolve().parent / 'study')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'figures')
    parser.add_argument('--measurement-id', default='n512_batch64')
    args = parser.parse_args()
    print(plot_study(args.study, args.output, args.measurement_id))
