"""
Rotated surface-code Z-memory experiment simulated with Pauli+  (phase-1 starting point).

  python demo_surface_code.py --d 3 --shots 2000 --p2 2e-3 --pleak 5e-3

Compares "Pauli" (p_leak = 0) against "Pauli+" (leakage on) with the *same* decoder
(uniform-weight space-time matching on the Z-checks, pymatching), so only the noise model
differs.  Also reports the leakage population per round and the detection-event rate.

Noise model (all knobs are plain GPCs -> swap in your own `leaky_gate_channel`-style builder):
  after CX      : leaky_gate_channel(p_depol=p2, p_leak, p_decay, p_transport, p_partner)
  after H/reset : single-qubit depolarizing p1
  readout       : classical flip with p_meas, leaked device reads as 1
"""
import argparse
import time

import numpy as np

from pauli_frame import PauliFrameSimulator, pauli_marginal_dict
from pauli_plus import (Circuit, PauliPlusSimulator, depolarizing, leaky_gate_channel, readout_bits)


class RotatedSurfaceCode:
    def __init__(self, d: int):
        self.d = d
        self.data = {(r, c): r * d + c for r in range(d) for c in range(d)}
        self.stabs = []  # (type, ancilla_index, [(NW, NE, SW, SE) device or None])
        nd = d * d
        for i in range(-1, d):
            for j in range(-1, d):
                typ = "X" if (i + j) % 2 == 0 else "Z"
                corners = [(i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1)]  # NW NE SW SE
                inside = [cr if cr in self.data else None for cr in corners]
                w = sum(c is not None for c in inside)
                if w == 4:
                    pass
                elif w == 2:
                    top_bottom = i in (-1, d - 1)
                    left_right = j in (-1, d - 1)
                    if not ((top_bottom and typ == "X") or (left_right and typ == "Z")):
                        continue
                else:
                    continue
                self.stabs.append((typ, nd + len(self.stabs), [self.data[c] if c else None for c in inside]))
        self.n = nd + len(self.stabs)
        self.zstabs = [s for s in self.stabs if s[0] == "Z"]
        self.logical_z = [self.data[(0, c)] for c in range(d)]  # Z string along row 0
        self._check_commutation()

    def _check_commutation(self):
        assert len(self.stabs) == self.d ** 2 - 1
        for a in self.stabs:
            for b in self.stabs:
                if a[0] != b[0]:
                    ov = len({q for q in a[2] if q is not None} & {q for q in b[2] if q is not None})
                    assert ov % 2 == 0, "X and Z stabilizers anticommute"
        zl = set(self.logical_z)
        for typ, _, qs in self.stabs:
            if typ == "X":
                assert len(zl & {q for q in qs if q is not None}) % 2 == 0


def build_circuit(code: RotatedSurfaceCode, rounds: int, p1=0.0, p2=0.0, p_leak=0.0,
                  p_decay=0.0, p_transport=0.0, p_partner=None):
    circ = Circuit(code.n)
    cx_ch = {}

    def cx(c, t):
        circ.cx(c, t)
        key = (c, t)
        if key not in cx_ch:
            cx_ch[key] = leaky_gate_channel([c, t], p_depol=p2, p_leak=p_leak, p_decay=p_decay,
                                            p_transport=p_transport, p_partner=p_partner)
        circ.channel(cx_ch[key])

    dep1 = {}

    def noise1(q):
        if p1 > 0:
            dep1.setdefault(q, depolarizing([q], p1))
            circ.channel(dep1[q])

    X_ORDER, Z_ORDER = (0, 1, 2, 3), (0, 2, 1, 3)  # indices into (NW, NE, SW, SE)
    anc_meas = []  # anc_meas[round][z_index] -> measurement index (Z ancillas only)
    all_anc_meas = []
    for _ in range(rounds):
        for typ, a, qs in code.stabs:
            circ.reset(a); noise1(a)
        for typ, a, qs in code.stabs:
            if typ == "X":
                circ.h(a); noise1(a)
        for step in range(4):
            for typ, a, qs in code.stabs:
                q = qs[(X_ORDER if typ == "X" else Z_ORDER)[step]]
                if q is None:
                    continue
                cx(a, q) if typ == "X" else cx(q, a)
        for typ, a, qs in code.stabs:
            if typ == "X":
                circ.h(a); noise1(a)
        row, zrow = {}, []
        for typ, a, qs in code.stabs:
            row[a] = circ.measure(a)
        zrow = [row[a] for typ, a, _ in code.zstabs]
        anc_meas.append(zrow)
        circ.snapshot()
    data_meas = [circ.measure(code.data[(r, c)]) for r in range(code.d) for c in range(code.d)]
    circ.snapshot()
    return circ, anc_meas, data_meas


def detectors_and_observable(code, bits, anc_meas, data_meas):
    """bits: (shots, n_meas) classical bits.  Returns det (shots, (rounds+1)*nz), obs (shots,)."""
    rounds, nz = len(anc_meas), len(code.zstabs)
    dets = np.zeros((bits.shape[0], (rounds + 1) * nz), dtype=np.uint8)
    for t in range(rounds):
        for s in range(nz):
            cur = bits[:, anc_meas[t][s]]
            prev = bits[:, anc_meas[t - 1][s]] if t > 0 else 0
            dets[:, t * nz + s] = cur ^ prev
    for s, (_, _, qs) in enumerate(code.zstabs):
        par = np.zeros(bits.shape[0], dtype=np.uint8)
        for q in qs:
            if q is not None:
                par ^= bits[:, data_meas[q]]
        dets[:, rounds * nz + s] = par ^ bits[:, anc_meas[-1][s]]
    obs = np.zeros(bits.shape[0], dtype=np.uint8)
    for q in code.logical_z:
        obs ^= bits[:, data_meas[q]]
    return dets, obs


MERGE = "smallest-weight"  # parallel edges (e.g. two data qubits on one boundary check) are merged


def matching_graph(code, rounds):
    import pymatching
    nz = len(code.zstabs)
    m = pymatching.Matching()
    for t in range(rounds + 1):
        for q in range(code.d ** 2):
            adj = [s for s, (_, _, qs) in enumerate(code.zstabs) if q in qs]
            fid = {0} if q in code.logical_z else set()
            if len(adj) == 2:
                m.add_edge(t * nz + adj[0], t * nz + adj[1], fault_ids=fid, weight=1.0, merge_strategy=MERGE)
            elif len(adj) == 1:
                m.add_boundary_edge(t * nz + adj[0], fault_ids=fid, weight=1.0, merge_strategy=MERGE)
    for t in range(rounds):
        for s in range(nz):
            m.add_edge(t * nz + s, (t + 1) * nz + s, weight=1.0)
    return m


def dem_matching(code, circ, anc_meas, data_meas, p_meas):
    """
    Matching graph from the circuit-level Pauli noise (a detector error model built by exact single-fault
    propagation through the Pauli-frame simulator).  This is the decoder a Pauli-only experiment would
    use: it knows nothing about leakage.  Edges get weights ln((1-p)/p) with p merged over all
    faults flipping the same detectors; faults flipping >2 Z-detectors (never happens for this schedule)
    are reported.  Only Z-type detectors are used (Z-memory, X errors).
    """
    import pymatching
    faults, probs = [], []
    for oi, op in enumerate(circ.ops):
        if op[0] != "channel":
            continue
        g = op[1]
        for pstr, p in pauli_marginal_dict(g).items():
            if set(pstr) == {"I"} or p <= 0:
                continue
            faults.append((oi, tuple((dev, c) for dev, c in zip(g.devices, pstr) if c != "I")))
            probs.append(p)
    flips = PauliFrameSimulator(code.n, seed=0).fault_flips(circ, faults)
    n_ch = len(faults)
    # classical readout flips as extra faults
    meas_faults = np.eye(circ.num_measurements, dtype=np.uint8)
    all_flips = np.concatenate([flips, meas_faults], axis=0)
    all_p = np.array(probs + [p_meas] * circ.num_measurements)
    keep = all_p > 0
    dets, obs = detectors_and_observable(code, all_flips, anc_meas, data_meas)
    edges = {}
    n_hyper = 0
    for f in np.flatnonzero(keep):
        dl = tuple(np.flatnonzero(dets[f]))
        if not dl and not obs[f]:
            continue
        if len(dl) == 0 or len(dl) > 2:
            n_hyper += int(len(dl) > 2)
            continue
        key = dl
        p = all_p[f]
        if key in edges:
            p0, o0 = edges[key]
            q = p0 * (1 - p) + p * (1 - p0)
            # keep the observable assignment of the more probable fault
            edges[key] = (q, o0 if p0 >= p else int(obs[f]))
        else:
            edges[key] = (p, int(obs[f]))
    m = pymatching.Matching()
    for dl, (p, o) in edges.items():
        w = float(np.log((1 - p) / p))
        fid = {0} if o else set()
        if len(dl) == 1:
            m.add_boundary_edge(int(dl[0]), fault_ids=fid, weight=w, merge_strategy="smallest-weight")
        else:
            m.add_edge(int(dl[0]), int(dl[1]), fault_ids=fid, weight=w, merge_strategy="smallest-weight")
    if n_hyper:
        print(f"warning: {n_hyper} faults flip more than 2 Z-detectors and were ignored")
    return m


def experiment(d, rounds, shots, seed, label, sim_kind="pauli+", **noise):
    code = RotatedSurfaceCode(d)
    p_meas = noise.pop("p_meas", 0.0)
    circ, anc_meas, data_meas = build_circuit(code, rounds, **noise)
    sim = (PauliFrameSimulator if sim_kind == "pauli" else PauliPlusSimulator)(code.n, seed=seed)
    t0 = time.time()
    raw, snaps = sim.sample(circ, shots)
    dt = time.time() - t0
    bits = readout_bits(raw, p_flip=p_meas, leaked_as="one", rng=np.random.default_rng(seed + 1))
    dets, obs = detectors_and_observable(code, bits, anc_meas, data_meas)
    pred = dem_matching(code, circ, anc_meas, data_meas, p_meas).decode_batch(dets).reshape(-1)
    p_L = float(np.mean(pred != obs))
    leak_pop = (snaps > 0).mean(axis=(0, 2))  # fraction of devices leaked after each round / at the end
    leaked_data_end = float((snaps[:, -1, : d * d] > 0).mean())
    print(f"[{label:7s}] d={d} rounds={rounds} shots={shots}  p_L={p_L:.4f} "
          f"(+-{np.sqrt(p_L * (1 - p_L) / shots):.4f})  det-rate={dets[:, d*0:].mean():.4f}  "
          f"leak-frac/round={np.round(leak_pop, 4).tolist()}  [{shots / dt:.0f} shots/s]")
    return p_L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--p1", type=float, default=5e-4)
    ap.add_argument("--p2", type=float, default=3e-3)
    ap.add_argument("--pleak", type=float, default=5e-3)
    ap.add_argument("--pdecay", type=float, default=0.02)
    ap.add_argument("--ptransport", type=float, default=0.1)
    ap.add_argument("--ppartner", type=float, default=0.5)
    ap.add_argument("--pmeas", type=float, default=5e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crosscheck", action="store_true", help="also run Pauli+ with p_leak=0")
    a = ap.parse_args()
    rounds = a.rounds or a.d

    # sanity: the noiseless circuit must give all-zero detectors and a trivial logical value
    code = RotatedSurfaceCode(a.d)
    circ, am, dm = build_circuit(code, rounds)
    raw, _ = PauliPlusSimulator(code.n, seed=123).sample(circ, 20)
    dets, obs = detectors_and_observable(code, raw.astype(np.uint8), am, dm)
    assert not dets.any() and not obs.any(), "noiseless detectors fired -> bad schedule"
    print("noiseless sanity check passed (all detectors 0, logical = 0)")

    common = dict(p1=a.p1, p2=a.p2, p_meas=a.pmeas)
    leaky = dict(p_leak=a.pleak, p_decay=a.pdecay, p_transport=a.ptransport, p_partner=a.ppartner)
    # "Pauli": regular Pauli-frame baseline. It receives the *same* noise objects as Pauli+, but
    # leakage transitions / leakage-induced errors are marginalised away (see pauli_frame.py).
    experiment(a.d, rounds, a.shots, a.seed, "Pauli", sim_kind="pauli", **leaky, **common)
    if a.crosscheck:  # Pauli+ with leakage switched off must agree with the frame simulator
        experiment(a.d, rounds, a.shots, a.seed, "P+ no-lk", p_leak=0.0, **common)
    experiment(a.d, rounds, a.shots, a.seed, "Pauli+", **leaky, **common)
