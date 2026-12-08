# Pauli+ Quantum Error-Correction Simulator

A Python implementation of a Pauli+ simulator for studying leakage in
quantum error-correction circuits, together with a regular Pauli-noise
baseline. The project includes a rotated surface-code memory experiment,
a matching decoder, distance sweeps, and validation tests.

## Table of contents

- [Project overview](#1-project-overview)
- [Package contents](#2-package-contents)
- [Validation](#3-validation)
- [Running simulations](#4-running-simulations)
  - [Noise parameters](#noise-parameters)
- [Experiments and results](#5-experiments-and-results)
  - [Experiment A — Joint reduction of leakage-related parameters](#experiment-a----joint-reduction-of-leakage-related-parameters)
  - [Experiment B — Leakage-probability sweep](#experiment-b----leakage-probability-sweep)
- [Overall conclusions](#6-overall-conclusions)
- [Statistical and methodological limitations](#7-statistical-and-methodological-limitations)
- [Relation to experimental surface-code results](#8-relation-to-experimental-surface-code-results)
- [Methodological reference and citations](#9-methodological-reference-and-citations)
  - [References](#references)

---

## 1. Project overview

The project compares two noise models on the same circuit framework:

-   **Pauli model:** a leakage-free, vectorized Pauli-frame simulator.
-   **Pauli+ model:** a stabilizer-tableau simulator extended with
    leakage labels for devices.

The central research question is how leakage and leakage-related
processes affect logical-memory performance as surface-code distance
increases.

The Pauli+ representation and operation rules are based on the methodological
description in the **Pauli+ simulator implementation** and **Generalized
Pauli Twirling approximation** sections of the supplementary information
listed in [Section 9](#9-methodological-reference-and-citations). This project
adapts that framework; it does not claim to reproduce the complete Google
Quantum AI hardware noise model or decoding pipeline.

The Pauli+ simulator represents each device as either remaining in the
computational subspace or occupying a leaked level, |2⟩
or |3⟩. Noise is represented through Generalized Pauli
Channels, which combine transitions into leaked levels with Pauli errors
on devices that remain computational.

The implementation follows the operation rules described for the Pauli+
model:

-   Clifford gates are skipped on leaked devices.
-   Measurements of leaked devices return the corresponding leaked
    level.
-   Reset removes leakage.
-   Leakage injection, decay, transport, and leakage-induced
    partner-error channels are implemented.

In the described memory simulations, leaked data devices can remain
leaked across subsequent rounds: they are parked in a Z-eigenstate,
disentangled from the remaining system, and skipped by later gates and
Pauli-error operations. They are not automatically restored merely
because another QEC round begins. A reset operation, where applied, is a
separate operation that can remove leakage.

## 2. Package contents

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `pauli_plus.py`                     Pauli+ core: Aaronson--Gottesman
                                      tableau, leakage labels, and
                                      Generalized Pauli Channels.

  `pauli_frame.py`                    Regular vectorized Pauli-frame
                                      baseline.

  `demo_surface_code.py`              Rotated surface-code
                                      memory-experiment generator and
                                      matching decoder built from Pauli
                                      noise.

  `sweep_distance.py`                 Runs logical-error simulations over
                                      code distances (d=3,5,7,9), and
                                      generates reports.

  `test_pauli_plus.py`                Validation tests.
  -----------------------------------------------------------------------


The Pauli baseline replaces each noise channel with its leakage-free
Pauli marginal. The two simulators therefore use the same circuit and
noise objects, allowing a comparison between the leakage-aware model and
its Pauli-only counterpart.

The decoder is built from the Pauli noise model alone. Unless the
decoder is explicitly extended, it should not be described as
leakage-aware.

## 3. Validation

The simulator is checked using:

-   Comparisons against a statevector reference for random Clifford,
    measurement, and reset circuits.
-   Comparisons against analytic leakage-population dynamics.
-   Cross-checks between the frame simulator and the tableau simulator.

These checks validate implementation components; they do not by
themselves establish that the chosen noise parameters reproduce a
particular hardware platform.

## 4. Running simulations

Run a single simulation with the `run` subcommand:

``` bash
python sweep_distance.py run --model pauli --d 9 --shots 100000
python sweep_distance.py run --model pauli+ --d 9 --shots 2000
```

Generate the report:

``` bash
python sweep_distance.py report
```

The report command produces a table and `sweep.png`.

The model choices shown above are `pauli` and `pauli+`. The distance
values used in the project sweeps are (3,5,7,9).

### Noise parameters

The baseline configuration used in the experiments documented here is:

``` python
DEFAULT_NOISE = dict(
    p1=5e-4,
    p2=3e-3,
    p_meas=5e-3,
    p_leak=5e-3,
    p_decay=0.02,
    p_transport=0.1,
    p_partner=0.5,
)
```

Parameter meanings should be interpreted according to their
implementation in the source code. In particular, this README does not
assume a more specific physical definition for `p_decay`, `p_transport`,
or `p_partner` than the channel implementation provides.

## 5. Experiments and results

Two complementary experiments were conducted.

### Experiment A --- Joint reduction of leakage-related parameters

This experiment compared two Pauli+ configurations. The single-qubit,
two-qubit, measurement, and decay parameters were held fixed; leakage,
transport, and partner-error probabilities were all reduced together.

  Parameter         Configuration A   Configuration B
  --------------- ----------------- -----------------
  `p1`                       0.0005            0.0005
  `p2`                        0.003             0.003
  `p_meas`                    0.005             0.005
  `p_leak`                    0.005             0.001
  `p_decay`                    0.02              0.02
  `p_transport`                 0.1              0.05
  `p_partner`                   0.5              0.25

The corresponding regular Pauli baseline under Configuration A was:

    Code distance   Pauli shots   Pauli failures   Pauli failure rate
  --------------- ------------- ---------------- --------------------
                3       400,000            1,469              0.3673%
                5       400,000              594              0.1485%
                7     1,000,000              471              0.0471%
                9       800,000              126             0.01575%

The Pauli baseline shows decreasing failure rates with increasing
distance in these runs, whereas the corresponding Pauli+ configuration
shows rapidly increasing failure rates. The shot counts are very
different between the two models, so the point estimates should be
interpreted alongside their statistical uncertainty. The qualitative
contrast is large, but this is not a fully shot-matched comparison.

Observed Pauli+ logical failure rates:

    Code distance          Configuration A         Configuration B
  --------------- ------------------------ -----------------------
                3   5.30% (1,060 / 20,000)   1.025% (205 / 20,000)
                5     14.05% (843 / 6,000)    0.9125% (73 / 8,000)
                7     26.13% (392 / 1,500)      1.20% (30 / 2,500)
                9     40.17% (482 / 1,200)      1.60% (40 / 2,500)

The final data-qubit leakage fractions were:

    Code distance   Configuration A   Configuration B
  --------------- ----------------- -----------------
                3             4.21%             0.82%
                5             7.99%             1.51%
                7            11.63%             2.04%
                9            14.44%             2.58%

**Interpretation:** The joint reduction of leakage, transport, and
partner-error probabilities is associated with a substantial improvement
in logical failure rates and lower final data leakage. Configuration A
exhibits sharply worsening logical failure rates with increasing
distance. Configuration B is much better, but its rates do not show
consistent suppression as distance increases.

**Limitation:** Because three parameters changed together, this
experiment cannot attribute the improvement to `p_leak` alone or
quantify the separate contribution of transport and partner errors.

### Experiment B --- Leakage-probability sweep

This experiment varied only `p_leak`, keeping all other listed noise
parameters at their baseline values:

``` python
p1=5e-4
p2=3e-3
p_meas=5e-3
p_decay=0.02
p_transport=0.1
p_partner=0.5
```

The leakage probabilities tested were:

``` python
p_leak_values = [5e-3, 2.5e-3, 1e-3, 5e-4, 0]
```

The corresponding regular Pauli baseline under Configuration A was:

    Code distance   Pauli shots   Pauli failures   Pauli failure rate
  --------------- ------------- ---------------- --------------------
                3       400,000            1,469              0.3673%
                5       400,000              594              0.1485%
                7     1,000,000              471              0.0471%
                9       800,000              126             0.01575%

The Pauli baseline shows decreasing failure rates with increasing
distance in these runs, whereas the corresponding Pauli+ configuration
shows rapidly increasing failure rates. The shot counts are very
different between the two models, so the point estimates should be
interpreted alongside their statistical uncertainty. The qualitative
contrast is large, but this is not a fully shot-matched comparison.

Observed Pauli+ logical failure rates:

  --------------------------------------------------------------------------
        `p_leak`            d=3            d=5            d=7            d=9
  -------------- -------------- -------------- -------------- --------------
           0.005   6.03% (603 /  13.90% (695 /  26.50% (530 /  38.20% (382 /
                        10,000)         5,000)         2,000)         1,000)

          0.0025   2.59% (259 /   5.04% (252 /  10.85% (217 /  17.40% (174 /
                        10,000)         5,000)         2,000)         1,000)

           0.001   1.27% (127 /    1.80% (90 /    2.85% (57 /    3.30% (33 /
                        10,000)         5,000)         2,000)         1,000)

          0.0005    0.74% (74 /    0.70% (35 /   0.771% (54 /   0.917% (55 /
                        10,000)         5,000)         7,000)         6,000)

               0    0.33% (33 /    0.20% (10 /    0.057% (4 /   0.0167% (1 /
                        10,000)         5,000)         7,000)         6,000)
  --------------------------------------------------------------------------

For `p_leak=0.0005` at distances 7 and 9, the table combines the initial
runs and additional 5,000-shot runs. For `p_leak=0` at distances 7 and
9, it likewise combines the initial runs with additional 5,000-shot
runs. The runs used different seeds.

The final data-qubit leakage fractions in the initial leakage sweep
were:

    `p_leak`     d=3     d=5      d=7      d=9
  ---------- ------- ------- -------- --------
       0.005   4.22%   8.02%   11.69%   14.52%
      0.0025   2.15%   4.21%    6.04%    7.53%
       0.001   0.83%   1.73%    2.48%    3.22%
      0.0005   0.42%   0.83%    1.28%    1.64%
           0      0%      0%       0%       0%

**Interpretation:** With all other noise parameters fixed, reducing
`p_leak` is associated with a systematic reduction in logical failure
probability. At the higher leakage probabilities, the logical failure
rate rises substantially with code distance. At `p_leak=0.0005`, the
measured rates are approximately flat across the tested distances. With
leakage generation disabled, the observed logical failure rates are
lower and decrease across the tested distances.

This supports the conclusion that leakage generation is an important
contributor to the degradation observed in these simulations. It also
shows that reducing leakage generation can mitigate that degradation.

**Important distinction:** Setting `p_leak=0` disables leakage
generation. It is not an implementation of active leakage removal.
Active leakage removal would allow leakage to occur and then apply an
operation that returns leaked devices to the computational subspace.

## 6. Overall conclusions

Taken together, the two experiments suggest:

1.  The Pauli+ model can exhibit substantially worse logical-memory
    performance than the leakage-free Pauli baseline under the tested
    noise conditions.
2.  Jointly reducing leakage, transport, and partner-error probabilities
    substantially improves performance, but that experiment cannot
    isolate the contribution of each parameter.
3.  The controlled leakage sweep provides more direct evidence that
    leakage generation itself contributes to the observed degradation.
4.  Persistent leakage accumulates over QEC rounds and is more prevalent
    at larger distances in the reported runs.
5.  At sufficiently low leakage probabilities, the strong
    distance-dependent degradation becomes much smaller in these
    experiments.
6.  The zero-leakage runs show low observed failure rates, but their
    relatively small failure counts mean that the precise rates and
    scaling behaviour remain uncertain.

The results motivate further investigation of leakage-aware decoding,
parameter ablation, and active leakage-removal mechanisms.

## 7. Statistical and methodological limitations

The results are exploratory rather than a definitive threshold study.

-   Shot counts differ by distance and configuration. Estimates based on
    a small number of logical failures have substantial statistical
    uncertainty.
-   Zero observed failures do not imply a zero logical error
    probability. For example, with zero failures in (N) independent
    shots, a rough 95% upper confidence bound is (3/N).
-   The number of QEC rounds changes with distance (`rounds = d`).
    Therefore, raw memory-failure probabilities compare experiments with
    different numbers of rounds; they are not directly equivalent to
    logical error probability per QEC cycle.
-   The decoder is built from Pauli noise alone. Its response to
    leakage-induced effects may not be optimal.
-   The multi-parameter experiment changes three probabilities
    simultaneously and cannot identify their individual causal
    contributions.
-   The leakage-probability sweep isolates `p_leak` within the specified
    simulator configuration, but does not establish a universal leakage
    threshold.
-   The simulations do not implement the active leakage-removal
    procedure used in hardware experiments unless such a procedure is
    explicitly added to the circuit and noise model.

For stronger conclusions, use larger shot counts where practical, report
confidence intervals, repeat runs with independent seeds, and perform
one-parameter-at-a-time ablations for `p_transport` and `p_partner`. To
compare scaling more directly, also analyze a consistently defined
per-round logical error metric.

## 8. Relation to experimental surface-code results

These simulations investigate a mechanism that is relevant to
experimental surface-code implementations: leakage can persist and
affect subsequent QEC operations, so treating all faults as ordinary
Pauli errors can be inadequate.

The results should not be interpreted as a direct reproduction of a
hardware experiment. The physical noise model, decoder, circuit
implementation, shot counts, and reported logical-error metric must be
matched before numerical comparisons with experimental results are
meaningful.

In particular, active leakage removal and simply lowering the
leakage-generation probability are different interventions.


## 9. Methodological reference and citations

The Pauli+ simulator in this project is based on the leakage-aware stabilizer
simulation framework described in the following supplementary information.
The most directly relevant material is:

- **Section XIV.A, “Noise models” (pp. 22–24):** describes the physical noise
  processes used in the paper's logical-memory simulations, including decay,
  dephasing, leakage, crosstalk, readout/reset, and depolarizing errors.
- **Section XIV.B.2, “Pauli+ simulator implementation” (pp. 25–26):** describes
  the leakage-subspace labels, the stabilizer state for devices remaining in
  the computational subspace, Generalized Pauli Channels, and how Clifford
  gates, measurements, resets, and leakage transitions are handled.
- **Section XIV.B.3, “Generalized twirling approximation” (pp. 27–28):**
  describes the approximation used to map general quantum channels to
  Generalized Pauli Channels.
- **Section XIV.C, “Comparison of Pauli+ and quantum simulations” (p. 28):**
  compares the Pauli+ simulation with the paper's quantum simulation.

The code in this repository is an independent implementation/adaptation of
these ideas using an Aaronson–Gottesman tableau and the package-specific
circuit, noise, and decoder components described above. The paper's
supplementary information is the methodological source; the numerical
experiments in this repository are this project's own simulations. In
particular, the project's Pauli-only matching decoder and its parameterized
noise channels should not be assumed to be identical to the paper's decoder
or hardware-calibrated noise model.

### References

[1] Google Quantum AI. (2022, July 21). *Supplementary materials for
“Suppressing quantum errors by scaling a surface code logical qubit”*
[Supplementary Information]. Nature. Section XIV, especially XIV.A and
XIV.B.2–XIV.B.3.

<https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-022-05434-1/MediaObjects/41586_2022_5434_MOESM1_ESM.pdf>

[2] Google Quantum AI. (2023). Suppressing quantum errors by scaling a surface
code logical qubit. *Nature, 614*, 676–681.
<https://doi.org/10.1038/s41586-022-05434-1>

[3] Gidney, C. (2021). Stim: A fast stabilizer circuit simulator. *Quantum, 5*, 497. https://doi.org/10.22331/q-2021-07-06-497

The supplementary PDF is dated July 21, 2022 and accompanies the Nature paper
published in 2023. It does not have a separate article DOI; the DOI above
identifies the associated paper.

