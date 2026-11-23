"""Evaluation timers count actual intervals once, including nested callers."""
from types import SimpleNamespace

import pytest

from skheros.methods import time_tracking
from skheros.methods.time_tracking import TIME_TRACK
from skheros.heros import HEROS
from .test_memoization import _make_mixed_dataset


def test_nested_evaluation_time_is_the_union_of_intervals(monkeypatch):
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(time_tracking, 'time', SimpleNamespace(time=lambda: clock.now))
    timer = TIME_TRACK()
    clock.now = 1.
    timer.rule_eval_time_start()
    clock.now = 2.
    timer.rule_eval_time_start()
    clock.now = 4.
    timer.rule_eval_time_stop()
    assert timer.time_rule_eval == 0.
    clock.now = 5.
    timer.rule_eval_time_stop()
    assert timer.time_rule_eval == 4.
    clock.now = 8.
    timer.rule_eval_time_start()
    clock.now = 9.
    timer.rule_eval_time_stop()
    assert timer.time_rule_eval == 5.
    assert timer._rule_eval_depth == 0
    with pytest.raises(RuntimeError, match='without a matching start'):
        timer.rule_eval_time_stop()


@pytest.mark.parametrize('enabled', [False, True])
def test_actual_learning_balances_nested_timers_and_phase_intervals(enabled, monkeypatch):
    X, y, categorical = _make_mixed_dataset(7)
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(time_tracking, 'time', SimpleNamespace(time=lambda: clock.now))
    phase_durations = []
    original_phase = HEROS.phase_one
    original_iteration = HEROS.run_iteration
    original_phase_two = HEROS.phase_two

    def iteration(h, instance):
        clock.now += 1.
        return original_iteration(h, instance)

    def phase(h):
        start = clock.now
        result = original_phase(h)
        phase_durations.append(clock.now - start)
        return result

    def phase_two(h):
        # An artificial long interval exposes accidental Phase II inclusion.
        clock.now += 100.
        return original_phase_two(h)

    monkeypatch.setattr(HEROS, 'run_iteration', iteration)
    monkeypatch.setattr(HEROS, 'phase_one', phase)
    monkeypatch.setattr(HEROS, 'phase_two', phase_two)
    h = HEROS(iterations=100, pop_size=60, model_iterations=5,
              model_pop_size=25, random_state=7, memoize=enabled).fit(
                  X, y, cat_feat_indexes=categorical)
    assert len(phase_durations) > 1
    assert h.timer.time_phase1 == sum(phase_durations) == 100.
    assert h.timer._rule_eval_depth == 0
