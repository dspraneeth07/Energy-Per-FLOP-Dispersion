<div align="center">

<img src="assets/logo.svg" width="116" alt="JouleLedger logo">

<h1>Energy per FLOP Is Not Constant: Measured Dispersion Across FLOP-Matched Training Workloads</h1>

<p><em>Five training workloads with the same FLOP count differ by a factor of about 94 in CPU energy per FLOP. A preregistered measurement with validated RAPL and NVML sensors.</em></p>

<p>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white" alt="Python: 3.14"></a>
<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch: 2.14"></a>
<a href="#preregistration"><img src="https://img.shields.io/badge/Preregistered-SHA--256-6f42c1" alt="Preregistered: SHA-256"></a>
<a href="tests/"><img src="https://img.shields.io/badge/Tests-111%20passing-2ea44f" alt="Tests: 111 passing"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-0a7bbb" alt="License: Apache 2.0"></a>
</p>

<p><a href="#overview">Overview</a> &nbsp;|&nbsp; <a href="#methodology">Methodology</a> &nbsp;|&nbsp; <a href="#main-results">Results</a> &nbsp;|&nbsp; <a href="#installation">Installation</a> &nbsp;|&nbsp; <a href="#reproducing-the-results">Reproduce</a> &nbsp;|&nbsp; <a href="#repository-structure">Structure</a> &nbsp;|&nbsp; <a href="#researcher">Researcher</a> &nbsp;|&nbsp; <a href="#citation">Citation</a></p>

</div>

---

## Overview

FLOP counts are widely used as a stand-in for the energy a training workload consumes. This study tests that assumption by direct measurement. Five families of training step were matched to the same FLOP count within 2% and run on one laptop, while CPU package energy (Intel RAPL) and GPU board energy (NVIDIA NVML) were read from sensors that first had to pass a load-response test.

Hypotheses, decision rules, sample size and analysis were fixed in a hashed preregistration before any confirmatory measurement, and every deviation from that protocol is documented.

The Python package is `jouleledger` (project name **JouleLedger**).

## Methodology

| | |
|:--|:--|
| **Workloads** | Dense layers, convolutions, a recurrent cell, embedding lookups, and elementwise updates with sparse products, matched to the same FLOP count within 2% |
| **Energy** | CPU package energy (RAPL) and GPU board energy (NVML); a sensor is used only after it passes a load-response test |
| **Design** | Randomized blocks with idle windows and a fixed reference kernel; a session is valid only if the reference kernel varies by at most 10% |
| **Estimand** | Ratio of net energy per FLOP between the most and least efficient family, with a block-bootstrap 95% interval |
| **Prediction** | Runtime, FLOPs and shape-derived memory traffic compared as predictors of energy on families held out from fitting |
| **Sessions** | Two CPU sessions and one GPU session |

<p align="center"><img src="assets/architecture.png" width="86%" alt="Measurement pipeline: frozen protocol, validated sensor, randomized blocks, raw power traces and analysis."></p>
<p align="center"><sub>Measurement pipeline: frozen protocol, validated sensor, randomized blocks, raw power traces and analysis.</sub></p>

## Main results

- At equal FLOPs, net CPU package energy per FLOP differed by a factor of **94.4** between the most and least efficient families (95% interval 78.1 to 119). An independent earlier session gave 93.6, and the GPU board gave 26.1.
- Package power changed little across families, so **energy followed runtime**. On held-out families, runtime alone predicted energy with a mean absolute percentage error of **19.9%**, against 63.7% for FLOPs alone. Shape-derived estimates of memory traffic did not improve the prediction.
- No session met the preregistered stability rule: background contention on the CPU and clock transitions on the GPU moved the reference kernel by more than 10%. The result is therefore reported as a replicated measurement rather than a confirmatory verdict.

<p align="center"><img src="assets/energy-per-flop.png" width="86%" alt="Net energy per FLOP for each workload family."></p>
<p align="center"><sub>Net energy per FLOP for each workload family.</sub></p>

## Tech stack

| | |
|:--|:--|
| **Language** | Python 3.14 |
| **Numerical computing** | NumPy, SciPy |
| **Deep learning** | PyTorch, CPU build |
| **Energy measurement** | Intel RAPL package energy, read through the Windows Energy Meter Interface or Linux sysfs, accepted only after a load-response test; NVIDIA NVML for the GPU session |
| **Plotting** | matplotlib |
| **Configuration** | PyYAML with JSON Schema validation |
| **Testing** | pytest |
| **Reproducibility** | SHA-256 hashed preregistration, fixed seeds and pinned package versions |

## Installation

The results were produced with Python 3.14 and the exact versions in `requirements.txt`. Any x86 laptop or desktop runs the tests and the re-analysis. A new measurement needs a readable CPU package energy counter and, for the GPU part, an NVIDIA GPU with NVML. Without a validated sensor the code records energy as not measured and decides no hypothesis.

```bash
git clone https://github.com/dspraneeth07/energy-per-flop-dispersion.git
cd energy-per-flop-dispersion
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the results

Every block starts from the repository root. These steps need no energy sensor, no GPU and no new training: the
analysis is recomputed from the saved records in `results/` and matches the reported numbers exactly.

**1. Run the tests** <sub>(111 tests)</sub>

```bash
python -m pytest tests -q
```

**2. Check the preregistration hash** <sub>(must match the digest recorded in `metadata.yaml`)</sub>

```bash
python verify_preregistration.py
```

**3. Recompute the primary session from its raw power traces** <sub>(a few seconds; reproduces every ratio, interval and prediction error)</sub>

```bash
cd src
python -m jouleledger.cli reanalyze --folder ../results/cpu-session-2
```

## Running the experiment again

A new run follows the same frozen protocol and decision rules, and refuses to start if the preregistration or its
configuration has changed. Measured quantities such as energy and timing depend on the machine, so a new run gives new
values for them.

**Detect the hardware and the energy sensors**

```bash
cd src
python -m jouleledger.cli detect
```

**CPU session (about 40 minutes on an otherwise idle machine)**

```bash
cd src
python -m jouleledger.cli run --config ../config.yaml --out ../results/my-session
```

**GPU session**

```bash
cd src
python -m jouleledger.cli run --config ../config.gpu.yaml --out ../results/my-gpu-session
```

## Repository structure

```
energy-per-flop-dispersion/
├── src/                        # source code
│   └── jouleledger/            # energy instrument: sensor readers, validation and measurement windows
├── shared/                     # measurement and accounting modules used by the experiment
├── tests/                      # unit, numerical and end-to-end tests
├── results/                    # every session: raw measurements, run records, analysis outputs and figures
├── notebooks/                  # notebooks that run the sessions on hosted hardware
├── assets/                     # logo, photo and the figures shown in this README
├── PREREGISTRATION.md          # protocol; the FROZEN block was fixed before the confirmatory run
├── PREREGISTRATION_GPU.md      # protocol of the GPU session
├── config.yaml                 # preregistered configuration, hashed together with the frozen block
├── config.small.yaml           # small configuration for the smoke run
├── config.gpu.yaml             # preregistered configuration of the GPU session
├── config.gpu.small.yaml       # small configuration for a GPU smoke run
├── metadata.yaml               # recorded preregistration hashes and run provenance
├── metrics.json                # headline metrics of the reported session
├── verify_preregistration.py   # recomputes the preregistration hashes
├── requirements.txt            # exact package versions
├── conftest.py                 # test configuration
├── CITATION.cff                # citation metadata
└── LICENSE                     # Apache License 2.0
```

## Preregistration

The hypotheses, decision rules, sample size and analysis were written down and hashed before the confirmatory run.
The text between `FROZEN:BEGIN` and `FROZEN:END` in the preregistration is hashed together with its configuration
file using SHA-256, with line endings normalised to LF:

| Files | SHA-256 |
|:--|:--|
| `PREREGISTRATION.md` + `config.yaml` | <code>62e6d47662bec2dcfb41d21caf9b381a9111bfc1891c7f2720a710cfddf05927</code> |
| `PREREGISTRATION_GPU.md` + `config.gpu.yaml` | <code>5f83b7bf47184006df71d30101f4d9608eb22a1e89319b99ce80ec4ff1c43168</code> |

Step 2 above recomputes this digest. Every deviation from the protocol is recorded with the session it affected in `results/`.

## Reproducibility

| Output | Reproducible? |
|:--|:--|
| Ratios, intervals and prediction errors | Exactly, from the saved raw power traces (bootstrap seeds are fixed) |
| FLOP and byte counts | Exactly, given the pinned library versions |
| Energy readings | No: they depend on the machine and its load, so a new session gives new values |

## Researcher

<table>
<tr>
<td width="168" align="center" valign="top">
<img src="assets/author.jpg" width="150" alt="Dhadi Sai Praneeth Reddy">
</td>
<td valign="top">

**Dhadi Sai Praneeth Reddy**<br>
B.Tech. student, Department of Computer Science and Engineering<br>
Vasavi College of Engineering (Autonomous), Hyderabad, India

Research on the measurement of general intelligence and its physical cost, energy-aware machine learning, agentic and multi-agent AI systems, cognitive security and sovereign language models. Every study is run under a preregistered protocol, and its code, raw measurements and analysis are released in full.

<a href="mailto:dspraneeth07@gmail.com">dspraneeth07@gmail.com</a> &nbsp;|&nbsp; <a href="https://orcid.org/0009-0002-1272-4666">ORCID 0009-0002-1272-4666</a> &nbsp;|&nbsp; <a href="https://dspraneeth07.in">dspraneeth07.in</a> &nbsp;|&nbsp; <a href="https://github.com/dspraneeth07">GitHub</a>

</td>
</tr>
</table>

## Citation

If you use this code or these results, please cite:

```bibtex
@misc{reddy2026energy,
  author       = {Dhadi Sai Praneeth Reddy},
  title        = {Energy per FLOP Is Not Constant: Measured Dispersion Across FLOP-Matched Training Workloads},
  year         = {2026},
  howpublished = {\url{https://github.com/dspraneeth07/energy-per-flop-dispersion}},
  note         = {Code, data and preregistration}
}
```

Machine-readable metadata is in `CITATION.cff`.

## License

Code: Apache License 2.0 (`LICENSE`). Documentation, figures and results: CC BY 4.0.
