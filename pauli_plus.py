"""
pauli_plus.py -- an independent re-implementation of the Pauli+ simulator
(stabilizer tracking + leakage labels, Markov-chain / Monte-Carlo style).

State of the simulator for n devices ("transmons"):
  * label vector  a[j] in {0, 2, 3}   (0 == "c", the computational subspace {|0>,|1>};
                                       2 and 3 are the leaked levels |2>, |3>)
  * a stabilizer state for the devices in the computational subspace.  It is stored as a fixed-size
    Aaronson-Gottesman tableau over all n devices; a leaked device is "parked" in a Z eigenstate,
    unentangled, and never touched by gates/errors again, which is equivalent to the paper's
    m-qubit state on the m non-leaked devices (m = number of a[j] == 0).

The four operation types of the paper:
  1. clifford  -- ideal Clifford on the computational subspace (skipped if any target leaked)
  2. measure   -- ideal standard-basis measurement, outcome in {0,1,2,3} (leaked -> its label)
  3. reset     -- ideal reset to |0>  (also removes leakage)
  4. channel   -- Generalized Pauli Channel (GPC): leakage transitions + Pauli errors on R

Outcome convention for measurement: 0/1 for computational outcomes, 2/3 if the device was
leaked.  Classical readout error is handled in post-processing (see `readout_bits`).

Notes on faithfulness to the paper
  * "Up" transitions (U): Z-basis measurement with a random outcome, then the device is
    parked.  This is exactly the paper's rule 4(ii) (drop G1, remove sigma_z from G2,
    random sign flip of G2), written in a basis-independent way.
  * "Down" transitions (D): the parked device becomes maximally mixed, i.e. the generator
    +-Z_j with a random sign (rule 4(iv)).
  * reset of an entangled device: implemented as (random-outcome Z measurement) + (set to
    +Z).  This keeps the *other* qubits' marginal state correctly mixed.  For the usual
    ancilla-reset-after-measurement it is identical to the paper's rule.
"""
from __future__ import annotations

import itertools
from bisect import bisect_right
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

C = 0  # label of the computational subspace
LEAK_LEVELS = (2, 3)


# ----------------------------------------------------------------------------------------
# Stabilizer state: Aaronson-Gottesman tableau over all n devices (destabilizers + stabilizers)
# ----------------------------------------------------------------------------------------
class StabilizerState:
    """
    CHP tableau.  Storage is qubit-major (X[q], Z[q] are contiguous vectors over the 2n rows) so that
    gates are cheap.  Rows 0..n-1 are destabilizers, rows n..2n-1 are stabilizers.

    Leaked devices are *not* removed: a leaked device is parked in a Z eigenstate, unentangled from
    everything else, and no gate or Pauli error ever touches it again (the simulator skips
    them).  This is equivalent to the paper's "m-qubit state on the computational devices" -- it just
    keeps the tableau shape fixed, which makes the deterministic-measurement case O(n) per row.
    """

    def __init__(self, n: int):
        self.n = n
        W = 2 * n
        self.X = np.zeros((n, W), dtype=np.uint8)
        self.Z = np.zeros((n, W), dtype=np.uint8)
        self.R = np.zeros(W, dtype=np.uint8)  # sign bit: row = (-1)^R * Pauli(X, Z)
        idx = np.arange(n)
        self.X[idx, idx] = 1       # destabilizer i = X_i
        self.Z[idx, n + idx] = 1   # stabilizer  i = Z_i   (|00...0>)

    # ---- Clifford gates (conjugation of every row) ---------------------------------------------
    def h(self, a: int):
        X, Z = self.X, self.Z
        self.R ^= X[a] & Z[a]
        t = X[a].copy()
        X[a] = Z[a]
        Z[a] = t

    def s(self, a: int):
        self.R ^= self.X[a] & self.Z[a]
        self.Z[a] ^= self.X[a]

    def sdg(self, a: int):
        self.z_gate(a)
        self.s(a)

    def x_gate(self, a: int):
        self.R ^= self.Z[a]

    def z_gate(self, a: int):
        self.R ^= self.X[a]

    def y_gate(self, a: int):
        self.R ^= self.X[a] ^ self.Z[a]

    def cx(self, c: int, t: int):
        X, Z = self.X, self.Z
        self.R ^= X[c] & Z[t] & (X[t] ^ Z[c] ^ 1)
        X[t] ^= X[c]
        Z[c] ^= Z[t]

    def cz(self, a: int, b: int):
        self.h(b)
        self.cx(a, b)
        self.h(b)

    def swap(self, a: int, b: int):
        self.cx(a, b)
        self.cx(b, a)
        self.cx(a, b)

    GATES = {
        "H": ("h", 1), "S": ("s", 1), "S_DAG": ("sdg", 1),
        "X": ("x_gate", 1), "Y": ("y_gate", 1), "Z": ("z_gate", 1),
        "CX": ("cx", 2), "CZ": ("cz", 2), "SWAP": ("swap", 2),
    }

    def apply_gate(self, name: str, targets: Sequence[int]):
        method, arity = self.GATES[name]
        assert len(targets) == arity
        getattr(self, method)(*targets)

    # ---- row algebra -----------------------------------------------------------------------------
    @staticmethod
    def _g(x1, z1, x2, z2):
        """Per-qubit phase exponent (mod 4 contribution) of multiplying Pauli1 * Pauli2."""
        return (x1 * z1 * (z2 - x2) + x1 * (1 - z1) * z2 * (2 * x2 - 1)
                + (1 - x1) * z1 * x2 * (1 - 2 * z2))

    def _rowsum_many(self, T: np.ndarray, i: int):
        """rows T <- rows T * row i  (same source row i for every target row)."""
        x1 = self.X[:, i].astype(np.int8)[:, None]
        z1 = self.Z[:, i].astype(np.int8)[:, None]
        x2 = self.X[:, T].astype(np.int8)
        z2 = self.Z[:, T].astype(np.int8)
        tot = 2 * self.R[T].astype(np.int32) + 2 * int(self.R[i]) + self._g(x1, z1, x2, z2).sum(axis=0, dtype=np.int32)
        self.R[T] = ((tot % 4) // 2).astype(np.uint8)
        self.X[:, T] ^= self.X[:, i][:, None]
        self.Z[:, T] ^= self.Z[:, i][:, None]

    # ---- operations used by the simulator ---------------------------------------------------------
    def measure(self, j: int, rng: np.random.Generator) -> int:
        """Z-basis measurement of device j; post-measurement state is stored in the tableau."""
        n = self.n
        xs = np.flatnonzero(self.X[j, n:])
        if xs.size:  # random outcome
            p = n + int(xs[0])
            T = np.flatnonzero(self.X[j])
            T = T[(T != p) & (T != p - n)]
            if T.size:
                self._rowsum_many(T, p)
            self.X[:, p - n] = self.X[:, p]
            self.Z[:, p - n] = self.Z[:, p]
            self.R[p - n] = self.R[p]
            out = int(rng.integers(2))
            self.X[:, p] = 0
            self.Z[:, p] = 0
            self.Z[j, p] = 1
            self.R[p] = out
            return out
        # deterministic: product of the stabilizers whose destabilizer anticommutes with Z_j
        sx = np.zeros(n, dtype=np.int8)
        sz = np.zeros(n, dtype=np.int8)
        sr = 0
        for i in np.flatnonzero(self.X[j, :n]):
            row = n + int(i)
            x1 = self.X[:, row].astype(np.int8)
            z1 = self.Z[:, row].astype(np.int8)
            tot = 2 * sr + 2 * int(self.R[row]) + int(self._g(x1, z1, sx, sz).sum())
            sr = (tot % 4) // 2
            sx ^= x1
            sz ^= z1
        return sr

    def reset(self, j: int, rng):
        """Reset device j to |0> (works on computational and parked-leaked devices alike)."""
        if self.measure(j, rng):
            self.x_gate(j)

    def drop(self, j: int, rng):
        """Computational -> leaked: Z measurement with random outcome, then park device j."""
        self.measure(j, rng)

    def randomize(self, j: int, rng):
        """Leaked -> computational: parked device becomes maximally mixed in the Z basis."""
        if rng.integers(2):
            self.x_gate(j)

    def apply_pauli(self, paulis: Dict[int, str]):
        """Conjugate by a Pauli error: flip sign of every row anticommuting with it."""
        flip = np.zeros(2 * self.n, dtype=np.uint8)
        for j, p in paulis.items():
            if p == "X":
                flip ^= self.Z[j]
            elif p == "Z":
                flip ^= self.X[j]
            elif p == "Y":
                flip ^= self.X[j] ^ self.Z[j]
        self.R ^= flip

    def generator_strings(self) -> List[str]:
        lut = {(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}
        n = self.n
        return [("-" if self.R[n + k] else "+") + "".join(lut[(int(self.X[q, n + k]), int(self.Z[q, n + k]))] for q in range(n))
                for k in range(n)]


# ----------------------------------------------------------------------------------------
# Generalized Pauli Channels
# ----------------------------------------------------------------------------------------
PauliDist = List[Tuple[float, str]]  # [(probability, "IXZ..."), ...] over the GPC devices


class GPC:
    """
    Generalized Pauli Channel on `devices` (k devices).

    spec maps an initial label tuple  i = (a[j1],...,a[jk])  to a list of transitions
        (P(i -> f), f, pauli_distribution)
    where pauli_distribution = [(p(sigma | i -> f), "IXZ...")] is a distribution over Pauli strings
    of length k that must be the identity outside R = {devices that start and end in c}.
    Missing probability mass is treated as "nothing happens" (i -> i, identity Pauli);
    initial label tuples not in `spec` are no-ops.
    """

    def __init__(self, devices: Sequence[int], spec: Dict[Tuple[int, ...], list]):
        self.devices = tuple(int(d) for d in devices)
        k = len(self.devices)
        if len(set(self.devices)) != k:
            raise ValueError("GPC devices must be distinct")
        self._tables: Dict[Tuple[int, ...], Tuple[list, list, float]] = {}
        identity = "I" * k
        for init, transitions in spec.items():
            init = tuple(init)
            joint: Dict[Tuple[Tuple[int, ...], str], float] = {}
            total = 0.0
            for prob, final, pdist in transitions:
                final = tuple(final)
                R = {i for i in range(k) if init[i] == C and final[i] == C}
                pdist = pdist if pdist else [(1.0, identity)]
                psum = sum(p for p, _ in pdist)
                if psum > 1 + 1e-9:
                    raise ValueError("Pauli distribution exceeds 1")
                pdist = list(pdist) + ([(1 - psum, identity)] if psum < 1 - 1e-12 else [])
                for pp, pstr in pdist:
                    if len(pstr) != k:
                        raise ValueError("Pauli string length != number of devices")
                    if any(pstr[i] != "I" and i not in R for i in range(k)):
                        raise ValueError(f"Pauli {pstr} acts outside R for {init}->{final}")
                    joint[(final, pstr)] = joint.get((final, pstr), 0.0) + prob * pp
                total += prob
            if total > 1 + 1e-9:
                raise ValueError(f"transition probabilities for {init} sum to {total} > 1")
            noop = (init, identity)
            joint[noop] = joint.get(noop, 0.0) + max(0.0, 1.0 - total)
            # no-op first -> cheap early exit when sampling
            items = [(noop, joint.pop(noop))] + sorted(joint.items(), key=lambda kv: -kv[1])
            cum, outs = [], []
            acc = 0.0
            for (final, pstr), p in items:
                if p <= 0:
                    continue
                acc += p
                cum.append(acc)
                outs.append((final, pstr))
            cum[-1] = 1.0
            noop_p = cum[0] if outs[0] == noop else 0.0
            self._tables[init] = (cum, outs, noop_p)

    def sample(self, init: Tuple[int, ...], rng) -> Optional[Tuple[Tuple[int, ...], str]]:
        """Draw (final label tuple, Pauli string); None means 'nothing happens'."""
        tab = self._tables.get(init)
        if tab is None:
            return None
        cum, outs, noop_p = tab
        u = rng.random()
        if u < noop_p:
            return None
        return outs[min(bisect_right(cum, u), len(outs) - 1)]


def pauli_distribution(k: int, R: Sequence[int], p: float) -> PauliDist:
    """With total probability p apply a uniformly random non-identity Pauli supported on R."""
    ident = "I" * k
    R = list(R)
    if not R or p <= 0:
        return [(1.0, ident)]
    errs = []
    for combo in itertools.product("IXYZ", repeat=len(R)):
        if all(c == "I" for c in combo):
            continue
        s = ["I"] * k
        for pos, c in zip(R, combo):
            s[pos] = c
        errs.append("".join(s))
    out = [(p / len(errs), e) for e in errs]
    out.append((1.0 - p, ident))
    return out


def pauli_channel(devices: Sequence[int], probs: Dict[str, float]) -> GPC:
    """Ordinary Pauli channel (no leakage) on devices that are in c; no-op if any is leaked."""
    k = len(devices)
    init = (C,) * k
    return GPC(devices, {init: [(1.0, init, [(p, s) for s, p in probs.items()])]})


def depolarizing(devices: Sequence[int], p: float) -> GPC:
    k = len(devices)
    init = (C,) * k
    return GPC(devices, {init: [(1.0, init, pauli_distribution(k, range(k), p))]})


def leaky_gate_channel(devices: Sequence[int], p_depol: float = 0.0, p_leak: float = 0.0,
                       p_decay: float = 0.0, p_transport: float = 0.0,
                       p_partner: Optional[float] = None) -> GPC:
    """
    A simple but complete GPC for a k-device gate (k = 1 or 2), levels {c, 2} only:
      * each device in c leaks to |2> with probability p_leak
        (1-(1-p_leak)(1-p_transport) if another device in the gate is leaked  -> leakage transport)
      * each leaked device decays back to c with probability p_decay (D: maximally mixed)
      * devices that stay in c get a depolarizing error with total probability p_depol,
        or p_partner when another device of the gate is leaked (leakage-induced error;
        default p_partner = p_depol).
    """
    devices = tuple(devices)
    k = len(devices)
    p_partner = p_depol if p_partner is None else p_partner
    spec = {}
    for init in itertools.product((C, 2), repeat=k):
        any_leaked = any(l != C for l in init)
        per = []
        for l in init:
            if l == C:
                p_up = (1 - (1 - p_leak) * (1 - p_transport)) if any_leaked else p_leak
                per.append({C: 1 - p_up, 2: p_up})
            else:
                per.append({2: 1 - p_decay, C: p_decay})
        trans = []
        for final in itertools.product((C, 2), repeat=k):
            prob = float(np.prod([per[i].get(final[i], 0.0) for i in range(k)]))
            if prob == 0.0:
                continue
            R = [i for i in range(k) if init[i] == C and final[i] == C]
            trans.append((prob, final, pauli_distribution(k, R, p_partner if any_leaked else p_depol)))
        spec[init] = trans
    return GPC(devices, spec)


# ----------------------------------------------------------------------------------------
# Circuit + simulator
# ----------------------------------------------------------------------------------------
class Circuit:
    def __init__(self, n: int):
        self.n = n
        self.ops: list = []
        self.num_measurements = 0
        self.num_snapshots = 0

    def _check(self, *t):
        for q in t:
            if not 0 <= q < self.n:
                raise IndexError(f"device {q} out of range")

    def gate(self, name: str, *targets: int):
        self._check(*targets)
        self.ops.append(("clifford", name, tuple(targets)))

    def h(self, a): self.gate("H", a)
    def s(self, a): self.gate("S", a)
    def x(self, a): self.gate("X", a)
    def y(self, a): self.gate("Y", a)
    def z(self, a): self.gate("Z", a)
    def cx(self, c, t): self.gate("CX", c, t)
    def cz(self, a, b): self.gate("CZ", a, b)

    def measure(self, j: int) -> int:
        self._check(j)
        self.ops.append(("measure", j))
        self.num_measurements += 1
        return self.num_measurements - 1

    def reset(self, j: int):
        self._check(j)
        self.ops.append(("reset", j))

    def channel(self, gpc: GPC):
        self._check(*gpc.devices)
        self.ops.append(("channel", gpc))

    def snapshot(self) -> int:
        """Record the leakage-label vector at this point of the circuit."""
        self.ops.append(("snapshot",))
        self.num_snapshots += 1
        return self.num_snapshots - 1


class PauliPlusSimulator:
    def __init__(self, n: int, seed: Optional[int] = None):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.state = StabilizerState(n)
        self.labels = np.zeros(n, dtype=np.int8)

    def reset_all(self):
        self.state = StabilizerState(self.n)
        self.labels[:] = C

    # -- the four operation types ---------------------------------------------------------
    def _clifford(self, name, targets):
        if any(self.labels[t] != C for t in targets):
            return  # rule 1(i): do nothing
        self.state.apply_gate(name, targets)

    def _measure(self, j) -> int:
        if self.labels[j] != C:
            return int(self.labels[j])  # rule 2(i)
        return self.state.measure(j, self.rng)

    def _reset(self, j):
        self.state.reset(j, self.rng)  # rule 3 (a parked leaked device is a Z eigenstate)
        self.labels[j] = C

    def _channel(self, gpc: GPC):
        J = gpc.devices
        init = tuple(int(self.labels[j]) for j in J)
        out = gpc.sample(init, self.rng)
        if out is None:
            return
        final, pstr = out
        ups, downs, stay, R = [], [], [], []
        for idx, j in enumerate(J):
            a, b = init[idx], final[idx]
            if a == C and b != C:
                ups.append((j, b))
            elif a != C and b == C:
                downs.append(j)
            elif a != C and b != C:
                stay.append((j, b))
            else:
                R.append(idx)
        for j, b in ups:  # (ii)
            self.state.drop(j, self.rng)
            self.labels[j] = b
        err = {J[i]: pstr[i] for i in R if pstr[i] != "I"}  # (iii)
        if err:
            self.state.apply_pauli(err)
        for j in downs:  # (iv)
            self.state.randomize(j, self.rng)
            self.labels[j] = C
        for j, b in stay:  # (v)
            self.labels[j] = b

    # -- run ----------------------------------------------------------------------------------
    def run(self, circuit: Circuit):
        """One Monte-Carlo sample. Returns (measurements[int8], snapshots[int8: n_snap x n])."""
        assert circuit.n == self.n
        self.reset_all()
        meas = np.empty(circuit.num_measurements, dtype=np.int8)
        snaps = np.empty((circuit.num_snapshots, self.n), dtype=np.int8)
        mi = si = 0
        for op in circuit.ops:
            kind = op[0]
            if kind == "clifford":
                self._clifford(op[1], op[2])
            elif kind == "channel":
                self._channel(op[1])
            elif kind == "measure":
                meas[mi] = self._measure(op[1])
                mi += 1
            elif kind == "reset":
                self._reset(op[1])
            elif kind == "snapshot":
                snaps[si] = self.labels
                si += 1
        return meas, snaps

    def sample(self, circuit: Circuit, shots: int):
        M = np.empty((shots, circuit.num_measurements), dtype=np.int8)
        S = np.empty((shots, circuit.num_snapshots, self.n), dtype=np.int8)
        for s in range(shots):
            M[s], S[s] = self.run(circuit)
        return M, S


def readout_bits(raw: np.ndarray, p_flip: float = 0.0, leaked_as: str = "one",
                 rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Post-process raw outcomes {0,1,2,3} into classical bits with symmetric readout error."""
    rng = rng or np.random.default_rng()
    bits = (raw > 0).astype(np.uint8) if leaked_as == "one" else raw.astype(np.uint8)
    if leaked_as == "random":
        bits = np.where(raw >= 2, rng.integers(0, 2, raw.shape), raw).astype(np.uint8)
    if p_flip > 0:
        bits ^= (rng.random(raw.shape) < p_flip).astype(np.uint8)
    return bits
