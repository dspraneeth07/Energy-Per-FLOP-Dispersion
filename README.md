<div align="center">

<img src="assets/logo.svg" width="116" alt="JouleLedger logo">

<h1>Energy per FLOP Is Not Constant: Measured Dispersion Across FLOP-Matched Training Workloads</h1>

<p><em>Five training workloads with the same FLOP count differ by a factor of about 94 in CPU energy per FLOP. A preregistered measurement with validated RAPL and NVML sensors.</em></p>

<p>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white" alt="Python: 3.14"></a>
<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch: 2.14"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-0a7bbb" alt="License: Apache 2.0"></a>
</p>

<p><a href="#summary">Summary</a> &nbsp;|&nbsp; <a href="#result">Result</a> &nbsp;|&nbsp; <a href="#preregistered-replication">Preregistered replication</a> &nbsp;|&nbsp; <a href="#reproduce">Reproduce</a> &nbsp;|&nbsp; <a href="#repository-layout">Layout</a> &nbsp;|&nbsp; <a href="#citation">Citation</a> &nbsp;|&nbsp; <a href="#license">License</a></p>

</div>

---

## Summary

FLOP counts are widely used as a stand-in for the energy a training workload consumes. This study tests that
assumption by direct measurement. Five families of training step (dense layers, convolutions, a recurrent cell,
embedding lookups, and elementwise updates with sparse products) were matched to the same FLOP count within 2% and
run on one laptop, while CPU package energy (Intel RAPL) and GPU board energy (NVIDIA NVML) were read from sensors
that first had to pass a load-response test. The estimand is the Joule Dispersion Index D<sub>J</sub>, the ratio of
mean net energy per FLOP between the most and the least efficient family, with a block-bootstrap 95% interval.
Hypotheses, decision rules, sample size and analysis were fixed in a hashed preregistration before any confirmatory
measurement, and every deviation from that protocol is documented. The Python package is `jouleledger` (project name
**JouleLedger**).

| | |
|:--|:--|
| **Workloads** | Five families matched to 6.15 × 10<sup>9</sup> FLOPs within 2%, at fp32 and batch 64, plus an attention family outside the panel |
| **Energy** | CPU package energy (RAPL) and GPU board energy (NVML); a sensor is used only after it passes a load-response test |
| **Design** | Ten randomized blocks with idle windows and a fixed reference kernel; a session is valid only if the reference kernel varies by at most 10% |
| **Prediction** | Runtime, FLOPs and shape-derived memory traffic compared as predictors of energy on families held out from fitting |

<p align="center"><img src="assets/architecture.png" width="86%" alt="Measurement pipeline: frozen protocol, validated sensor, randomized blocks, raw power traces and analysis."></p>
<p align="center"><sub>Measurement pipeline: frozen protocol, validated sensor, randomized blocks, raw power traces and analysis.</sub></p>

## Result

At equal FLOPs, net CPU package energy per FLOP differed by a factor of **94.4** between the most and the least
efficient families in the primary session. No session met the preregistered stability rule (reference-kernel
coefficient of variation at most 0.10), so the result is reported as a replicated measurement, not a confirmatory
verdict.

| Session | Sensor | D<sub>J</sub> | 95% interval | Reference-kernel CV (limit 0.10) | Status |
|:--|:--|--:|:--|--:|:--|
| `cpu-session-2` (primary) | CPU package, RAPL | 94.4 | 78.1 to 119.0 | 0.165 | `INVALID_SESSION` |
| `cpu-session-1` | CPU package, RAPL | 93.6 | 55.8 to 148.1 | 0.782 | `INVALID_SESSION` |
| `gpu-session-1` | GPU board, NVML | 26.0 | 17.4 to 46.7 | 0.249 | `INVALID_SESSION` |

Energy followed runtime. Mean absolute percentage error of held-out energy predictions in the primary session (each
family predicted by a model fitted on the other five):

| Predictor | Held-out error |
|:--|--:|
| Runtime only | 19.9% |
| FLOPs and runtime | 22.0% |
| FLOPs, shape-derived bytes, runtime and a constant | 30.7% |
| FLOPs only | 63.7% |
| FLOPs and shape-derived bytes | 108.2% |

Every number comes from `results/<session>/metrics.json`. Shape-derived estimates of memory traffic did not improve
the prediction.

<p align="center"><img src="assets/energy-per-flop.png" width="86%" alt="Net energy per FLOP for each workload family."></p>
<p align="center"><sub>Net energy per FLOP for each workload family.</sub></p>

## Preregistered replication

Because no original session met the stability rule, the primary hypothesis has not yet been tested. A new,
independent CPU session will test it under a new preregistration: across the five FLOP-matched
families, mean net CPU package energy per FLOP differs by a factor of at least 3. The session runs the code and the
configuration of this repository unchanged, with the same seed, and adds a quiet-machine start gate and a cooldown.
At most three attempts are made, a new attempt follows only one refused by a validity gate, the first valid attempt
is the confirmatory one, and the stability rule is never relaxed.

The full protocol is [`prereg/Atlas-E2AGI-I-GAI-001-JouleLedger-Preregistration-v1.0.pdf`](prereg/Atlas-E2AGI-I-GAI-001-JouleLedger-Preregistration-v1.0.pdf).
The replication code (gate wrapper, replication analysis, simulator, dry run and tests) is in `replication/`.

**OSF registration:** [osf.io/gx3zn](https://osf.io/gx3zn/), DOI [10.17605/OSF.IO/GX3ZN](https://doi.org/10.17605/OSF.IO/GX3ZN), registered 2026-12-12 before any replication session. Details and the protocol's SHA-256 are in [`prereg/OSF.md`](prereg/OSF.md).

**Timeline:** study conducted 8 November 2026 · code published 12 December 2026 · replication preregistered on OSF 12 December 2026

**Amendment 1** ([`prereg/AMENDMENT-1.md`](prereg/AMENDMENT-1.md), filed on OSF as version 2 of the registration on 2026-12-15, before any replication data): turbo off, CPU frequency and temperature logging, and background activity paused during each attempt. It follows suggestions from Sebastian Kiss.


Every command runs from the repository root:

```bash
pip install -r replication/requirements-replication.txt
python replication/rep_common.py --verify     # digest guard: must report no mismatches
python -m pytest replication/tests            # replication tests (107)
python replication/dryrun.py --smoke          # dry run on simulated attempts, no measurement
```

The first command checks the SHA-256 digests of `config.yaml` and `src/` against the values pinned in the
preregistration. The dry run analyses 10 simulated scenarios with planted effects, plus a smoke run of the package
without an energy sensor, and must report every scenario as PASS; it rewrites
`replication/dryrun/dryrun_report.json` with identical content. A measured attempt is started only by
`python replication/gate_wrapper.py`, which refuses to launch outside this repository and unless the digests match
and the machine is quiet. Attempts write to `replication/runs/`; nothing is written to `results/`.

## Reproduce

The results were produced with Python 3.14 and the exact versions in `requirements.txt`. Any x86 laptop or desktop
runs the tests and the re-analysis. A new measurement needs a readable CPU package energy counter and, for the GPU
part, an NVIDIA GPU with NVML. Without a validated sensor the code records energy as not measured and decides no
hypothesis.

```bash
git clone https://github.com/dspraneeth07/Energy-Per-FLOP-Dispersion.git
cd Energy-Per-FLOP-Dispersion
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

These steps start from the repository root and need no energy sensor, no GPU and no new training: the analysis is
recomputed from the saved records in `results/` and matches the reported numbers exactly.

```bash
python -m pytest tests -q                  # 111 tests
python verify_preregistration.py           # preregistration hashes, must match metadata.yaml
cd src
python -m jouleledger.cli reanalyze --folder ../results/cpu-session-2   # every ratio, interval and error
```

The preregistration hashes cover the text between `FROZEN:BEGIN` and `FROZEN:END` together with its configuration
file, with line endings normalised to LF:

| Files | SHA-256 |
|:--|:--|
| `PREREGISTRATION.md` + `config.yaml` | <code>62e6d47662bec2dcfb41d21caf9b381a9111bfc1891c7f2720a710cfddf05927</code> |
| `PREREGISTRATION_GPU.md` + `config.gpu.yaml` | <code>5f83b7bf47184006df71d30101f4d9608eb22a1e89319b99ce80ec4ff1c43168</code> |

A new session follows the same frozen protocol and refuses to start if the preregistration or its configuration has
changed. Energy and timing depend on the machine and its load, so a new session gives new values for them.

```bash
cd src
python -m jouleledger.cli detect                                                   # hardware and sensors
python -m jouleledger.cli run --config ../config.yaml --out ../results/my-session    # CPU, about 40 minutes
python -m jouleledger.cli run --config ../config.gpu.yaml --out ../results/my-gpu-session
```

| Output | Reproducible? |
|:--|:--|
| Ratios, intervals and prediction errors | Exactly, from the saved raw power traces (bootstrap seeds are fixed) |
| FLOP and byte counts | Exactly, given the pinned library versions |
| Energy readings | No: they depend on the machine and its load |

## Repository layout

```
Energy-Per-FLOP-Dispersion/
├── src/
│   └── jouleledger/            # energy instrument, workloads, ledger models and analysis; `cli.py` is the entry point
├── shared/                     # shared measurement API
├── tests/                      # unit, numerical and end-to-end tests
├── replication/                # preregistered replication: gate wrapper, analysis, simulator, dry run and tests
├── prereg/                     # preregistration of the replication (PDF)
├── results/                    # every session: raw measurements, run records, analysis outputs and figures
├── notebooks/                  # notebooks that run the sessions on hosted hardware
├── assets/                     # logo, author photo and the figures shown in this README
├── PREREGISTRATION.md          # protocol; the FROZEN block was fixed before the confirmatory run
├── PREREGISTRATION_GPU.md      # protocol of the GPU session
├── config.yaml                 # preregistered configuration, hashed together with the frozen block
├── config.small.yaml           # small configuration for the smoke run
├── config.gpu.yaml             # preregistered configuration of the GPU session
├── config.gpu.small.yaml       # small configuration for a GPU smoke run
├── metadata.yaml               # recorded preregistration hashes and run provenance
├── metrics.json                # headline metrics of the primary session
├── verify_preregistration.py   # recomputes the preregistration hashes
├── requirements.txt            # exact package versions
├── conftest.py                 # test configuration
├── CITATION.cff                # citation metadata
└── LICENSE                     # Apache License 2.0
```

## Citation

If you use this code or these results, please cite:

```bibtex
@misc{reddy2026energy,
  author       = {Dhadi Sai Praneeth Reddy},
  title        = {Energy per FLOP Is Not Constant: Measured Dispersion Across FLOP-Matched Training Workloads},
  year         = {2026},
  howpublished = {\url{https://github.com/dspraneeth07/Energy-Per-FLOP-Dispersion}},
  note         = {Code, data and preregistration}
}
```

Machine-readable metadata is in `CITATION.cff`.

**Author.** Dhadi Sai Praneeth Reddy, Department of Computer Science and Engineering, Vasavi College of Engineering
(Autonomous), Hyderabad, India. <a href="mailto:dspraneeth07@gmail.com">dspraneeth07@gmail.com</a> &nbsp;|&nbsp;
<a href="https://orcid.org/0009-0002-1272-4666">ORCID 0009-0002-1272-4666</a> &nbsp;|&nbsp;
<a href="https://dspraneeth07.in">dspraneeth07.in</a>

## License

Code: Apache License 2.0 (`LICENSE`). Documentation, figures and results: CC BY 4.0.
