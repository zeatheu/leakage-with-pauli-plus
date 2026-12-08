"""
Distance sweep: regular Pauli (frame) vs Pauli+ for the rotated surface-code Z-memory.

Run points one at a time (each appends one line to results.jsonl, so long runs can be split):

  python sweep_distance.py run --model pauli  --d 9 --shots 100000
  python sweep_distance.py run --model pauli+ --d 9 --shots 2000
  python sweep_distance.py report            # table + sweep.png

Both models get the SAME circuit/noise objects and the SAME decoder (a Pauli-noise detector-error-model matching graph, blind to leakage),
so any difference is due to leakage (leakage population, transport, leakage-induced partner errors).
Rounds = d.  Several `run` calls for the same (model, d, noise) are pooled in `report`.
"""
import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np

from demo_surface_code import (RotatedSurfaceCode, build_circuit, detectors_and_observable, dem_matching)
from pauli_frame import PauliFrameSimulator
from pauli_plus import PauliPlusSimulator, readout_bits

DEFAULT_NOISE = dict(p1=5e-4, p2=3e-3, p_meas=5e-3, p_leak=5e-4, p_decay=0.02, p_transport=0.1, p_partner=0.5)


def run_point(model, d, shots, seed, noise, batch):
    code = RotatedSurfaceCode(d)
    rounds = d
    nz = dict(noise)
    p_meas = nz.pop("p_meas")
    circ, anc_meas, data_meas = build_circuit(code, rounds, **nz)
    matcher = dem_matching(code, circ, anc_meas, data_meas, p_meas)
    sim = (PauliFrameSimulator if model == "pauli" else PauliPlusSimulator)(code.n, seed=seed)
    rng = np.random.default_rng(seed + 7919)
    fails = events = done = 0
    leak_sum = np.zeros(circ.num_snapshots)
    leak_data_end = 0.0
    t0 = time.time()
    while done < shots:
        b = min(batch, shots - done)
        raw, snaps = sim.sample(circ, b)
        bits = readout_bits(raw, p_flip=p_meas, leaked_as="one", rng=rng)
        dets, obs = detectors_and_observable(code, bits, anc_meas, data_meas)
        pred = matcher.decode_batch(dets).reshape(-1)
        fails += int(np.sum(pred != obs))
        events += float(dets.sum())
        leak_sum += (snaps > 0).mean(axis=2).sum(axis=0)
        leak_data_end += float((snaps[:, -1, : d * d] > 0).mean(axis=1).sum())
        done += b
    return dict(model=model, d=d, rounds=rounds, shots=shots, fails=fails,
                det_rate=events / (shots * dets.shape[1]), leak_frac_by_round=(leak_sum / shots).tolist(),
                leak_data_end=leak_data_end / shots, noise=noise, seed=seed, seconds=time.time() - t0)


def load(path):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            rows = [json.loads(l) for l in f if l.strip()]
    return rows


PAULI_KEYS = ("p1", "p2", "p_meas")  # the Pauli baseline depends only on these


def report(path, png):
    rows = load(path)
    pauli = defaultdict(list)
    plus = defaultdict(list)
    for r in rows:
        if r["model"] == "pauli":
            pauli[(json.dumps({k: r["noise"][k] for k in PAULI_KEYS}, sort_keys=True), r["d"])].append(r)
        else:
            plus[(json.dumps(r["noise"], sort_keys=True), r["d"])].append(r)

    def pool(rs):
        shots = sum(r["shots"] for r in rs)
        fails = sum(r["fails"] for r in rs)
        p = fails / shots
        se = max(np.sqrt(p * (1 - p) / shots), 1.0 / shots) if fails else 1.0 / shots
        return dict(p=p, se=se, fails=fails, shots=shots,
                    det=sum(r["det_rate"] * r["shots"] for r in rs) / shots,
                    leak=sum(r["leak_frac_by_round"][-1] * r["shots"] for r in rs) / shots)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        noises_all = sorted({k[0] for k in plus})
        fig, axes = plt.subplots(1, max(1, len(noises_all)), figsize=(5 * max(1, len(noises_all)), 3.8), squeeze=False)
    except ImportError:
        plt, axes = None, None
    for ni, nz in enumerate(sorted({k[0] for k in plus})):
        noise = json.loads(nz)
        pk = json.dumps({k: noise[k] for k in PAULI_KEYS}, sort_keys=True)
        print("\nPauli+ noise:", nz)
        print(f"{'d':>2} | {'Pauli p_L (fails)':>24} | {'Pauli+ p_L (fails)':>24} | {'ratio':>6} | {'det Pauli':>9} {'det Pauli+':>10} | leaked frac at end")
        tab = {"pauli": {}, "pauli+": {}}
        for d in (3, 5, 7, 9):
            a_ = pool(pauli[(pk, d)]) if pauli.get((pk, d)) else None
            b_ = pool(plus[(nz, d)]) if plus.get((nz, d)) else None
            tab["pauli"][d], tab["pauli+"][d] = a_, b_
            f = lambda x: f"{x['p']:.2e} +- {x['se']:.1e} ({x['fails']})".rjust(24) if x else f"{'-':>24}"
            ratio = f"{b_['p'] / a_['p']:.1f}" if a_ and b_ and a_["p"] > 0 else "-"
            print(f"{d:>2} | {f(a_)} | {f(b_)} | {ratio:>6} | {a_['det'] if a_ else float('nan'):>9.4f} "
                  f"{b_['det'] if b_ else float('nan'):>10.4f} | {b_['leak'] if b_ else float('nan'):.4f}")
        for model in ("pauli", "pauli+"):
            ds = [d for d in (3, 5, 7, 9) if tab[model][d] and tab[model][d]["p"] > 0]
            lam = [tab[model][x]["p"] / tab[model][y]["p"] for x, y in zip(ds[:-1], ds[1:]) if y == x + 2]
            if lam:
                print(f"   Lambda ({model}) d->d+2:", ", ".join(f"{v:.2f}" for v in lam))
        if plt:
            ax = axes[0][ni]
            for model, mk, lab in (("pauli", "o-", "Pauli"), ("pauli+", "s-", "Pauli+")):
                ds = [d for d in (3, 5, 7, 9) if tab[model][d]]
                ax.errorbar(ds, [max(tab[model][d]["p"], 0.5 / tab[model][d]["shots"]) for d in ds],
                            yerr=[tab[model][d]["se"] for d in ds], fmt=mk, capsize=3, label=lab)
            ax.set_yscale("log"); ax.set_xticks([3, 5, 7, 9]); ax.grid(alpha=0.3, which="both"); ax.legend()
            ax.set_xlabel("code distance d"); ax.set_ylabel("logical error probability (d rounds)")
            ax.set_title(f"p_leak={noise['p_leak']}, transport={noise['p_transport']}, partner={noise['p_partner']}", fontsize=8)
    if plt:
        fig.tight_layout(); fig.savefig(png, dpi=160); print("\nsaved", png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", choices=["pauli", "pauli+"], required=True)
    r.add_argument("--d", type=int, required=True)
    r.add_argument("--shots", type=int, required=True)
    r.add_argument("--batch", type=int, default=None)
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--out", default="results.jsonl")
    for k, v in DEFAULT_NOISE.items():
        r.add_argument("--" + k.replace("_", ""), type=float, default=v, dest=k)
    p = sub.add_parser("report")
    p.add_argument("--out", default="results.jsonl")
    p.add_argument("--png", default="sweep.png")
    a = ap.parse_args()
    if a.cmd == "run":
        noise = {k: getattr(a, k) for k in DEFAULT_NOISE}
        batch = a.batch or (20000 if a.model == "pauli" else 500)
        seed = a.seed if a.seed is not None else int(time.time()) % 10**6
        res = run_point(a.model, a.d, a.shots, seed, noise, batch)
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")
        print(f"{a.model:6s} d={a.d} shots={a.shots} fails={res['fails']} p_L={res['fails']/a.shots:.3e} "
              f"det={res['det_rate']:.4f} [{res['seconds']:.0f}s]")
    else:
        report(a.out, a.png)
