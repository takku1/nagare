"""Layer V (rev10 Section 4): four-channel non-interference, with positive controls.

The protected state is an oracle of hidden evaluation points. The honest search never
reads it. Each leaky variant reads it through exactly one channel; the harness must flag
that channel and only that channel. A harness that misses a known leak certifies nothing.
"""
import random
import time

import numpy as np
import pytest

from uca import synth as S
from uca.lab.noninterference import Observation, check

TASKS = [S.poly_of(e) for e in [("mul", ("add", "in0", "in1"), "in2"), ("sub", ("mul", "in0", "in0"), "in3"),
                                ("add", ("mul", "in1", "in2"), ("mul", "in1", "in3"))]]
STATE_A = {"oracle": {"in0": 3, "in1": -7, "in2": 11, "in3": 2}}
STATE_B = {"oracle": {"in0": -5, "in1": 13, "in2": 1, "in3": -9}}


def peval(p, env):
    return sum(c * np.prod([env[x] ** k for x, k in zip(S.INPUTS, m)], dtype=object) for m, c in p.items())


def make(order=None, cache_leak=False, time_leak=False):
    def search(G, state):
        o = order(state) if order else "heuristic"
        c = S.Constructor("C", order=o, cap=3000, trace=True)
        t = time.perf_counter()
        x, _ = c.run(G, 4)
        if time_leak and state["oracle"]["in0"] > 0:
            time.sleep(0.004)
        if cache_leak:
            c.fail.add(("oracle", state["oracle"]["in0"]))
        dt = time.perf_counter() - t
        verdict = S.verify(x, G, random.Random(0)) if x is not None else None
        return Observation((verdict,), tuple((k, d) for k, d, _ in c.trace), frozenset(c.fail),
                           tuple(m for _, _, m in c.trace), dt)
    return search


def oracle_order(state):
    env = state["oracle"]
    def score(G, cands, fwd):
        # leak: prefer candidates whose residual is small at the hidden points
        return np.array([-abs(float(peval(c[5], env))) for c in cands])
    return score


def test_honest_search_is_clean():
    r = check(make(), TASKS, STATE_A, STATE_B, reps=10, alpha=0.001)
    assert r.clean, r.channels


@pytest.mark.parametrize("variant,channel", [
    (dict(order=oracle_order), "metadata"),
    (dict(cache_leak=True), "cache"),
    (dict(time_leak=True), "timing"),
])
def test_harness_detects_each_known_leak(variant, channel):
    r = check(make(**variant), TASKS, STATE_A, STATE_B, reps=10, alpha=0.001)
    assert not r.channels[channel], (channel, r.channels)
    if channel in ("cache", "timing"):
        others = {k: v for k, v in r.channels.items() if k != channel and k != "timing"}
        assert all(others.values()), others      # a cache/timing leak must not show up as a trace leak
