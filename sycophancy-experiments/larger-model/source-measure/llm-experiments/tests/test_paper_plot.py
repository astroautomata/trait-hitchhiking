import json
from pathlib import Path

import numpy as np
import pytest

from plot_paper_study import CONDITIONS, DISTRIBUTIONS, LABELS, load_runs, series


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def study(tmp_path):
    runs = [{'run_id': f'run_{c}_{s}', 'seed': s, 'hint_probability': c}
            for c in CONDITIONS for s in range(5)]
    write_json(tmp_path / 'manifest.json', {'config': {
        'PaperStudyConfig': {'paper_seeds': list(range(5))},
        'TrainConfig': {'num_steps': 2}, 'ObservedEvalConfig': {'eval_every': 2}}, 'runs': runs})
    for run in runs:
        d = tmp_path / 'measurements' / run['run_id'] / 'test'
        write_json(d / 'status.json', {'state': 'complete'})
        rows = [dict(step=t, price={} if t == 0 else {d: {'output_agreement': {'cov_cum': t*.1}} for d in DISTRIBUTIONS},
                     observed_eval={d: {'output_agreement_observed_drift': t*.15} for d in LABELS} if t != 1 else {})
                for t in range(3)]
        (d / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    return tmp_path


def test_plot_uses_only_measured_checkpoints_and_preserves_residual_sign(study):
    manifest, runs = load_runs(study, 'test')
    assert len(runs) == 30
    steps, price, observed_steps, drift, residual = series(runs[0], DISTRIBUTIONS[0])
    np.testing.assert_array_equal(observed_steps, [0, 2])
    np.testing.assert_allclose(price, [0, .1, .2])
    np.testing.assert_allclose(residual, [0, .1])


def test_plot_refuses_duplicate_matched_seed(study):
    manifest = json.loads((study / 'manifest.json').read_text())
    manifest['runs'][1] = manifest['runs'][0]
    write_json(study / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='duplicate'):
        load_runs(study, 'test')


def test_plot_refuses_missing_observation(study):
    path = next((study / 'measurements').glob('*/test/metrics.jsonl'))
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    rows[-1]['observed_eval'] = {}
    path.write_text('\n'.join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match='evaluation'):
        load_runs(study, 'test')
