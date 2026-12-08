"""Run with:  python test_pauli_plus.py   (or pytest)"""
import itertools
from collections import Counter

import numpy as np

from pauli_plus import (C, GPC, Circuit, PauliPlusSimulator, depolarizing, leaky_gate_channel,
                        pauli_channel)


# ---------------------------------------------------------------- statevector reference ------
class StateVec:
    I = np.eye(2)
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    Z = np.diag([1, -1])
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    S = np.diag([1, 1j])

    def __init__(self, n, rng):
        self.n, self.rng = n, rng
        self.psi = np.zeros(2 ** n, complex)
        self.psi[0] = 1

    def _apply1(self, U, q):
        psi = self.psi.reshape([2] * self.n)
        psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [q])), 0, q)
        self.psi = psi.reshape(-1)

    def gate(self, name, t):
        if name in ("H", "S", "X", "Y", "Z"):
            self._apply1(getattr(self, name), t[0])
        elif name == "CX":
            psi = self.psi.reshape([2] * self.n).copy()
            idx = [slice(None)] * self.n
            idx[t[0]] = 1
            sub = psi[tuple(idx)]
            ax = t[1] if t[1] < t[0] else t[1] - 1
            psi[tuple(idx)] = np.flip(sub, axis=ax)
            self.psi = psi.reshape(-1)
        elif name == "CZ":
            self.gate("H", (t[1],)); self.gate("CX", t); self.gate("H", (t[1],))

    def measure(self, q):
        psi = self.psi.reshape([2] * self.n)
        p1 = float(np.sum(np.abs(np.take(psi, 1, axis=q)) ** 2))
        out = int(self.rng.random() < p1)
        proj = np.zeros(2); proj[out] = 1
        self._apply1(np.diag(proj), q)
        self.psi /= np.linalg.norm(self.psi)
        return out

    def reset(self, q):
        if self.measure(q):
            self._apply1(self.X, q)


def random_circuit(n, depth, rng, with_noise=False):
    ops = []
    for _ in range(depth):
        r = rng.random()
        if r < 0.35:
            ops.append(("clifford", str(rng.choice(["H", "S", "X", "Z", "Y"])), (int(rng.integers(n)),)))
        elif r < 0.7:
            a, b = rng.choice(n, 2, replace=False)
            ops.append(("clifford", str(rng.choice(["CX", "CZ"])), (int(a), int(b))))
        elif r < 0.85:
            ops.append(("measure", int(rng.integers(n))))
        else:
            ops.append(("reset", int(rng.integers(n))))
    ops += [("measure", q) for q in range(n)]
    return ops


def run_ref(n, ops, rng):
    sv, out = StateVec(n, rng), []
    for op in ops:
        if op[0] == "clifford":
            sv.gate(op[1], op[2])
        elif op[0] == "measure":
            out.append(sv.measure(op[1]))
        elif op[0] == "reset":
            sv.reset(op[1])
    return tuple(out)


def test_against_statevector():
    rng = np.random.default_rng(1)
    for trial in range(12):
        n = int(rng.integers(2, 5))
        ops = random_circuit(n, 25, rng)
        circ = Circuit(n)
        circ.ops = list(ops)
        circ.num_measurements = sum(1 for o in ops if o[0] == "measure")
        shots = 3000
        sim = PauliPlusSimulator(n, seed=trial)
        a = Counter(tuple(int(v) for v in sim.run(circ)[0]) for _ in range(shots))
        b = Counter(run_ref(n, ops, rng) for _ in range(shots))
        keys = set(a) | set(b)
        tv = 0.5 * sum(abs(a[k] - b[k]) for k in keys) / shots
        assert tv < 0.06, f"trial {trial}: total-variation distance {tv:.3f}"
    print("ok  random Clifford+measure+reset circuits match statevector reference")


# ---------------------------------------------------------------- stabilizer-state sanity -----
def test_ghz_and_deterministic():
    n = 4
    c = Circuit(n)
    c.h(0)
    for i in range(n - 1):
        c.cx(i, i + 1)
    for i in range(n):
        c.measure(i)
    sim = PauliPlusSimulator(n, seed=0)
    res = Counter(tuple(sim.run(c)[0]) for _ in range(2000))
    assert set(res) == {(0, 0, 0, 0), (1, 1, 1, 1)}
    assert abs(res[(0, 0, 0, 0)] / 2000 - 0.5) < 0.05
    print("ok  GHZ correlations")


def test_reset_entangled():
    c = Circuit(2)
    c.h(0); c.cx(0, 1)
    c.reset(0)
    c.measure(0); c.measure(1)
    sim = PauliPlusSimulator(2, seed=2)
    res = Counter(tuple(int(v) for v in sim.run(c)[0]) for _ in range(2000))
    assert res[(0, 0)] + res[(0, 1)] == 2000 and abs(res[(0, 1)] / 2000 - 0.5) < 0.05
    print("ok  reset of half a Bell pair leaves partner maximally mixed")


# ---------------------------------------------------------------- leakage rules -------------
def test_leak_up_from_bell():
    # Bell pair, device 0 leaks with certainty: outcome 2 on dev 0, dev 1 maximally mixed
    gpc = GPC([0], {(C,): [(1.0, (2,), None)]})
    c = Circuit(2)
    c.h(0); c.cx(0, 1); c.channel(gpc); c.measure(0); c.measure(1)
    sim = PauliPlusSimulator(2, seed=3)
    res = Counter(tuple(int(v) for v in sim.run(c)[0]) for _ in range(2000))
    assert set(res) <= {(2, 0), (2, 1)} and abs(res[(2, 1)] / 2000 - 0.5) < 0.05
    print("ok  leak-up traces out entangled partner correctly")


def test_clifford_skipped_when_leaked():
    gpc = GPC([0], {(C,): [(1.0, (2,), None)]})
    c = Circuit(2)
    c.channel(gpc)
    c.cx(0, 1)       # skipped
    c.x(0)           # skipped
    c.x(1)           # runs
    c.measure(0); c.measure(1)
    meas = PauliPlusSimulator(2, seed=4).run(c)[0]
    assert tuple(meas) == (2, 1)
    print("ok  Cliffords involving leaked devices are skipped")


def test_leak_down_and_reset():
    up = GPC([0], {(C,): [(1.0, (2,), None)]})
    down = GPC([0], {(2,): [(1.0, (C,), None)]})
    c = Circuit(1)
    c.h(0); c.channel(up); c.channel(down); c.measure(0)
    res = Counter(int(PauliPlusSimulator(1, seed=s).run(c)[0][0]) for s in range(2000))
    assert abs(res[1] / 2000 - 0.5) < 0.05  # decayed state is maximally mixed
    c = Circuit(1)
    c.x(0); c.channel(up); c.reset(0); c.measure(0)
    assert PauliPlusSimulator(1, seed=0).run(c)[0][0] == 0
    print("ok  leakage decay (D) and reset remove leakage")


def test_leak_level_hopping_and_two_device_gpc():
    # level 2 -> 3 hopping on a leaked device, 2-device GPC with mixed U/D/R/L categories
    spec = {
        (C, 2): [(0.5, (2, C), None), (0.5, (C, 3), [(1.0, "XI")])],
    }
    gpc = GPC([0, 1], {**spec, (2, 3): [(1.0, (3, 2), None)]})
    c = Circuit(2)
    c.channel(GPC([1], {(C,): [(1.0, (2,), None)]}))
    c.channel(gpc)
    c.measure(0); c.measure(1)
    res = Counter(tuple(int(v) for v in PauliPlusSimulator(2, seed=s).run(c)[0]) for s in range(2000))
    # (C,2)->(2,C) w.p. .5 : outcome (2,0 or 1 random since dev1 decays maximally mixed)
    # (C,2)->(C,3) w.p. .5 : dev0 in C with X applied to |0> -> 1 ; dev1 leaked level 3
    assert res[(1, 3)] > 850 and (res[(2, 0)] + res[(2, 1)]) > 850
    c = Circuit(2)
    c.channel(GPC([0], {(C,): [(1.0, (2,), None)]}))
    c.channel(GPC([1], {(C,): [(1.0, (3,), None)]}))
    c.channel(gpc)
    c.measure(0); c.measure(1)
    assert tuple(PauliPlusSimulator(2, seed=0).run(c)[0]) == (3, 2)
    print("ok  multi-device GPC with all four categories (R, U, D, L)")


def test_leakage_population_matches_markov_chain():
    p_leak, p_decay, steps = 0.02, 0.1, 30
    ch = leaky_gate_channel([0], p_leak=p_leak, p_decay=p_decay)
    c = Circuit(1)
    for _ in range(steps):
        c.channel(ch)
    c.snapshot()
    sim = PauliPlusSimulator(1, seed=5)
    shots = 20000
    pop = np.mean([sim.run(c)[1][0, 0] > 0 for _ in range(shots)])
    q = 0.0
    for _ in range(steps):
        q = q * (1 - p_decay) + (1 - q) * p_leak
    assert abs(pop - q) < 0.01, (pop, q)
    print(f"ok  leakage population {pop:.4f} vs analytic {q:.4f}")


def test_pauli_channel_statistics():
    p = 0.2
    c = Circuit(1)
    c.channel(pauli_channel([0], {"X": p}))
    c.measure(0)
    sim = PauliPlusSimulator(1, seed=7)
    f = np.mean([sim.run(c)[0][0] for _ in range(20000)])
    assert abs(f - p) < 0.01
    c = Circuit(1)
    c.channel(depolarizing([0], 0.3))
    c.measure(0)
    f = np.mean([sim.run(c)[0][0] for _ in range(20000)])
    assert abs(f - 0.3 * 2 / 3) < 0.01      # X and Y flip the Z outcome
    print("ok  Pauli channel statistics")


def test_pauli_frame_matches_pauli_plus_without_leakage():
    """Frame vs tableau simulator on a noisy compute-uncompute circuit (noiseless outcome = all 0)."""
    from pauli_frame import PauliFrameSimulator
    n = 5
    c = Circuit(n)
    c.h(0)
    for i in range(n - 1):
        c.cx(i, i + 1)
    c.channel(leaky_gate_channel([0, 1], p_depol=0.1))
    c.channel(depolarizing([2], 0.2))
    c.s(3)
    c.channel(depolarizing([3, 4], 0.15))
    c.s(3); c.s(3); c.s(3)   # S^4 = I overall, but the noise above sits between the S gates
    c.channel(pauli_channel([1], {"Z": 0.2, "Y": 0.05}))
    c.cz(1, 2)
    c.cz(1, 2)
    c.channel(leaky_gate_channel([2, 3], p_depol=0.12, p_leak=0.0))
    for i in reversed(range(n - 1)):
        c.cx(i, i + 1)
    c.h(0)
    for i in range(n):
        c.measure(i)
    shots = 20000
    M1, _ = PauliFrameSimulator(n, seed=0).sample(c, shots)
    M2, _ = PauliPlusSimulator(n, seed=1).sample(c, 5000)

    def stats(M):
        M = M.astype(float)
        pairs = [np.mean(M[:, i] * M[:, j]) for i in range(n) for j in range(i + 1, n)]
        return np.concatenate([M.mean(axis=0), pairs])

    d = np.abs(stats(M1) - stats(M2)).max()
    assert stats(M1)[:n].max() > 0.05 and d < 0.03, d
    print(f"ok  Pauli-frame simulator agrees with tableau simulator (max stat diff {d:.3f})")


if __name__ == "__main__":
    test_pauli_frame_matches_pauli_plus_without_leakage()
    test_against_statevector()
    test_ghz_and_deterministic()
    test_reset_entangled()
    test_leak_up_from_bell()
    test_clifford_skipped_when_leaked()
    test_leak_down_and_reset()
    test_leak_level_hopping_and_two_device_gpc()
    test_leakage_population_matches_markov_chain()
    test_pauli_channel_statistics()
    print("all tests passed")
