"""Independent real-queue regressions for opt-in H3 under the no-ceiling model.

Jobs run until done or cancelled: no per-shot/episode GPU budget, no wall-clock
deadline. GPU usage is recorded on the job as ``resource_metrics['gpu_seconds']``.
Workers/probes/clocks are controlled CPU fixtures and make no GPU cleanup claim.
"""
from __future__ import annotations

import pytest

from orchestrator.platform.settings import Settings
from tests.jobs.test_queue import build, make_job, persisted


def h3_job(job_id, *, shot='s1', episode='ep1'):
    return make_job(job_id=job_id, type='h3_candidate', shot_id=shot, episode_id=episode,
                    required_vram_gb=1.0, required_ram_gb=1.0, required_disk_gb=1.0)


def spend(env, seconds, *, job_id='seed', shot='s1', episode='ep1'):
    def work(job):
        job.progress = .5
        env.clock.now += seconds
        return 'controlled completed work'

    return env.queue.run(h3_job(job_id, shot=shot, episode=episode), work)


@pytest.mark.parametrize('seconds', [60.0, 90.0, 100000.0])
def test_long_h3_work_is_never_stopped_by_elapsed_time(tmp_path, seconds):
    env = build(tmp_path)
    assert spend(env, seconds) == 'controlled completed work'
    record = persisted(env.root, 'seed')
    assert record['state'] == 'completed'
    assert record['resource_metrics']['gpu_seconds'] >= seconds


def test_gpu_usage_is_recorded_per_job_and_never_refuses_later_work(tmp_path):
    env = build(tmp_path)
    spend(env, 600.0, job_id='first')
    reopened = build(tmp_path)
    calls = []
    assert reopened.queue.run(h3_job('second'), lambda job: calls.append(job.job_id) or 'ok') == 'ok'
    assert calls == ['second']
    assert persisted(reopened.root, 'first')['resource_metrics']['gpu_seconds'] >= 600.0
    assert not (tmp_path / 'jobs' / 'budgets.json').exists(), 'removed budget ledger was recreated'


def test_legacy_budget_settings_are_ignored_and_h3_defaults_are_unchanged():
    defaults = Settings()
    assert defaults.minimax_h3.enabled is False
    env_budget = {'gpu_minutes_per_shot': 1 / 60, 'per_shot_wall_clock_seconds': .2}
    # Legacy keys must not cap work: a tiny legacy ceiling is ignored.
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as tmp:
        env = build(pathlib.Path(tmp), budget=env_budget)
        assert spend(env, 500.0) == 'controlled completed work'


def test_waiting_for_lease_does_not_consume_gpu_time(tmp_path):
    env = build(tmp_path)
    env.lease.after_acquire = lambda: setattr(env.clock, 'now', env.clock.now + 2.0)
    calls = []

    def immediate(job):
        calls.append(job.job_id)
        return 'completed without GPU time'

    assert env.queue.run(h3_job('waited-not-computed'), immediate) == 'completed without GPU time'
    assert calls == ['waited-not-computed']
    gpu = persisted(env.root, 'waited-not-computed')['resource_metrics'].get('gpu_seconds', 0.0)
    assert gpu == pytest.approx(0.0, abs=1e-6)


def test_lease_wait_does_not_expire_the_job(tmp_path):
    env = build(tmp_path)
    env.lease.after_acquire = lambda: setattr(env.clock, 'now', env.clock.now + 5000.0)
    calls = []
    assert env.queue.run(h3_job('slow-lease'), lambda job: calls.append(job.job_id) or 'ok') == 'ok'
    assert calls == ['slow-lease']
