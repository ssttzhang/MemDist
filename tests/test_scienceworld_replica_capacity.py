"""Model-profile admission reaches the actual runner without GPU services."""
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('capacity', [0, -1])
def test_batch_rejects_nonpositive_capacity_before_loading_data(capacity):
    ns = runpy.run_path(str(ROOT / 'scripts/scienceworld/run_memrl_batch.py'))
    with pytest.raises(SystemExit) as error:
        ns['main'](['--experiment-config', 'absent', '--evidence-dir', 'absent',
                    '--selection-plan', 'absent', '--resource-registry', 'absent',
                    '--credential-root', 'absent', '--replica-capacity', str(capacity)])
    assert error.value.code == 2


@pytest.mark.parametrize('capacity,tp', [(8, 1), (16, 4)])
def test_campaign_transports_model_profile_admission(tmp_path, monkeypatch, capacity, tp):
    ns = runpy.run_path(str(ROOT / 'python/memdist/benchmarks/scienceworld/campaign.py'))
    g = ns['main'].__globals__
    raw = dict(benchmark='scienceworld', model='/base', embedding_model='/embedding',
               data_root='/data', runtime={})
    raw['runtime'].update(replica_capacity=capacity, policy_tensor_parallel_size=tp,
                          episode_batch_size=(8 // tp) * capacity)
    raw['output_dir'] = str(tmp_path / 'transport')
    config = tmp_path / 'config.json'; config.write_text(json.dumps(raw))
    case = SimpleNamespace(case_id='sciworld_1', task_name='fixture')
    g['load_selection'] = lambda _: SimpleNamespace(train=(case,), control=(), test=(), discovery_batches=(('sciworld_1',),))
    captured = {}
    class Captured(Exception):
        pass
    def session(**kwargs):
        captured.update(kwargs)
        raise Captured
    g['MemRLCommandSession'] = session
    with pytest.raises(Captured):
        ns['main'](['--runtime-config', str(config), '--selection-plan', 'unused',
                    '--run-root', str(tmp_path / 'run'), '--run'])
    args = captured['runner_args']
    assert args[args.index('--replica-capacity') + 1] == str(capacity)
    assert args[args.index('--policy-replicas') + 1] == str(8 // tp)
