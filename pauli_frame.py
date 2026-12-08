"""
pauli_frame.py -- the "regular Pauli" baseline (no leakage), as a Pauli-frame simulator.

Same Circuit / GPC interface as pauli_plus.py, so the *same* circuit and noise objects can be run
through either simulator and compared.  Leakage is simply not simulated:

  * every GPC is replaced by its Pauli marginal: the Pauli distribution of the all-computational
    initial label, conditioned on no device leaving the computational subspace (renormalised).
    For `leaky_gate_channel` this is exactly the depolarizing part (p_depol), so "Pauli" is
    "Pauli+ with the leakage transitions and leakage-induced partner errors removed".
  * everything else is standard Pauli-frame propagation (Fowler / Stim style), vectorised over shots:
      - one noiseless reference sample is taken with the stabilizer tableau (random outcomes allowed),
      - each shot carries a Pauli frame (x, z bit per device) that flips the reference outcomes,
      - measurement / reset randomise the z-frame of the device (collapse).

`sample()` returns (measurements[shots, n_meas], snapshots[shots, n_snap, n]) like
PauliPlusSimulator.sample (snapshots are all zero: nothing ever leaks).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from pauli_plus import C, GPC, Circuit, PauliPlusSimulator


def pauli_marginal_dict(gpc: GPC):
    """{pauli string: probability} of the leakage-free version of a GPC (see module docstring)."""
    k = len(gpc.devices)
    init = (C,) * k
    tab = gpc._tables.get(init)
    ident = "I" * k
    if tab is None:
        return {ident: 1.0}
    cum, outs, _ = tab
    probs, prev = {}, 0.0
    for c, (final, pstr) in zip(cum, outs):
        p, prev = c - prev, c
        if final == init:  # drop outcomes in which some device leaks
            probs[pstr] = probs.get(pstr, 0.0) + p
    tot = sum(probs.values())
    return {s: p / tot for s, p in probs.items()} if tot > 0 else {ident: 1.0}


def pauli_marginal(gpc: GPC):
    """(cum_probs, xmask[outcomes, k], zmask[outcomes, k]) for the leakage-free version of a GPC."""
    probs = pauli_marginal_dict(gpc)
    strs = list(probs)
    cum = np.cumsum([probs[s] for s in strs])
    cum[-1] = 1.0
    xm = np.array([[c in "XY" for c in s] for s in strs], dtype=np.uint8)
    zm = np.array([[c in "ZY" for c in s] for s in strs], dtype=np.uint8)
    return cum, xm, zm


class PauliFrameSimulator:
    def __init__(self, n: int, seed: Optional[int] = None):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self._marg = {}

    def _reference(self, circuit: Circuit) -> np.ndarray:
        ref_circ = Circuit(circuit.n)
        ref_circ.ops = [op for op in circuit.ops if op[0] not in ("channel", "snapshot")]
        ref_circ.num_measurements = circuit.num_measurements
        meas, _ = PauliPlusSimulator(self.n, seed=int(self.rng.integers(2**31))).run(ref_circ)
        return meas.astype(np.uint8)

    def sample(self, circuit: Circuit, shots: int):
        assert circuit.n == self.n
        n, rng = self.n, self.rng
        ref = self._reference(circuit)
        fx = np.zeros((shots, n), dtype=np.uint8)
        fz = np.zeros((shots, n), dtype=np.uint8)
        meas = np.empty((shots, circuit.num_measurements), dtype=np.int8)
        mi = 0
        for op in circuit.ops:
            kind = op[0]
            if kind == "clifford":
                name, t = op[1], op[2]
                if name == "H":
                    q = t[0]; fx[:, q], fz[:, q] = fz[:, q].copy(), fx[:, q].copy()
                elif name == "S" or name == "S_DAG":
                    fz[:, t[0]] ^= fx[:, t[0]]
                elif name == "CX":
                    c, tg = t
                    fx[:, tg] ^= fx[:, c]
                    fz[:, c] ^= fz[:, tg]
                elif name == "CZ":
                    a, b = t
                    fz[:, a] ^= fx[:, b]
                    fz[:, b] ^= fx[:, a]
                elif name == "SWAP":
                    a, b = t
                    fx[:, [a, b]] = fx[:, [b, a]]
                    fz[:, [a, b]] = fz[:, [b, a]]
                # X, Y, Z only change signs: no effect on the frame
            elif kind == "measure":
                q = op[1]
                meas[:, mi] = ref[mi] ^ fx[:, q]
                fz[:, q] = rng.integers(0, 2, shots, dtype=np.uint8)
                mi += 1
            elif kind == "reset":
                q = op[1]
                fx[:, q] = 0
                fz[:, q] = rng.integers(0, 2, shots, dtype=np.uint8)
            elif kind == "channel":
                g = op[1]
                if id(g) not in self._marg:
                    self._marg[id(g)] = pauli_marginal(g)
                cum, xm, zm = self._marg[id(g)]
                if len(cum) == 1:
                    continue
                idx = np.minimum(np.searchsorted(cum, rng.random(shots), side="right"), len(cum) - 1)
                for i, dev in enumerate(g.devices):
                    fx[:, dev] ^= xm[idx, i]
                    fz[:, dev] ^= zm[idx, i]
        snaps = np.zeros((shots, circuit.num_snapshots, n), dtype=np.int8)
        return meas, snaps

    # ---- deterministic single-fault propagation (used to derive decoder graphs) ------------------------
    def fault_flips(self, circuit: Circuit, faults):
        """
        faults: list of (op_index, ((device, 'X'|'Y'|'Z'), ...)): one single-Pauli fault per entry,
        injected right after circuit.ops[op_index]; all channels are otherwise switched off.
        Returns uint8 array [len(faults), num_measurements] of measurement flips relative to the
        noiseless run (every fault is its own 'shot', so one pass handles all of them).
        """
        n, nf = self.n, len(faults)
        fx = np.zeros((nf, n), dtype=np.uint8)
        fz = np.zeros((nf, n), dtype=np.uint8)
        flips = np.zeros((nf, circuit.num_measurements), dtype=np.uint8)
        by_op = {}
        for f, (op_i, paulis) in enumerate(faults):
            by_op.setdefault(op_i, []).append((f, paulis))
        mi = 0
        for oi, op in enumerate(circuit.ops):
            kind = op[0]
            if kind == "clifford":
                name, t = op[1], op[2]
                if name == "H":
                    q = t[0]; fx[:, q], fz[:, q] = fz[:, q].copy(), fx[:, q].copy()
                elif name in ("S", "S_DAG"):
                    fz[:, t[0]] ^= fx[:, t[0]]
                elif name == "CX":
                    fx[:, t[1]] ^= fx[:, t[0]]
                    fz[:, t[0]] ^= fz[:, t[1]]
                elif name == "CZ":
                    fz[:, t[0]] ^= fx[:, t[1]]
                    fz[:, t[1]] ^= fx[:, t[0]]
                elif name == "SWAP":
                    a, b = t
                    fx[:, [a, b]] = fx[:, [b, a]]
                    fz[:, [a, b]] = fz[:, [b, a]]
            elif kind == "measure":
                flips[:, mi] = fx[:, op[1]]
                mi += 1
            elif kind == "reset":
                fx[:, op[1]] = 0
                fz[:, op[1]] = 0
            if oi in by_op:
                for f, paulis in by_op[oi]:
                    for dev, p in paulis:
                        if p in "XY":
                            fx[f, dev] ^= 1
                        if p in "ZY":
                            fz[f, dev] ^= 1
        return flips
