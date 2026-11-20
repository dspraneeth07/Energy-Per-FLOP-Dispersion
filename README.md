# Energy per FLOP Is Not Constant: Measured Dispersion Across FLOP-Matched Training Workloads

**Dhadi Sai Praneeth Reddy**<br>
Department of Computer Science and Engineering, Vasavi College of Engineering (Autonomous), Hyderabad, India

[Paper (PDF)](paper/paper.pdf) | [Preregistration](PREREGISTRATION.md) | [Results](results/) | [Citation](#citation)

This repository contains the code, the preregistration, the raw measurements and the analysis for the paper. Every
number, table and figure in the paper can be regenerated from the files here.

## Overview

FLOP counts are routinely used as a stand-in for the energy a training workload consumes. This study tests that assumption directly. Five families of training step (dense layers, convolutions, a recurrent cell, embedding lookups, and elementwise updates with sparse products) were matched to the same FLOP count within 2% and run on one laptop, while CPU package energy (Intel RAPL) and GPU board energy (NVIDIA NVML) were read from sensors that first had to pass a load-response test. Hypotheses, decision rules, sample size and analysis were fixed in a hashed preregistration before any confirmatory run.

## Main results

- At equal FLOPs, net CPU package energy per FLOP differed by a factor of **94.4** between the most and least efficient families (95% block-bootstrap interval 78.1 to 119). An independent earlier session gave 93.6; the GPU board gave 26.1.
- Package power changed little across families, so energy tracked runtime. On held-out families, runtime alone predicted energy with a mean absolute percentage error of **19.9%**, against 63.7% for FLOPs alone. Shape-derived estimates of memory traffic did not improve the prediction.
- No session met the preregistered stability criterion: background contention on the CPU and clock transitions on the GPU moved a fixed reference kernel by more than 10%. The paper therefore reports a replicated measurement rather than a confirmatory verdict, and lists every deviation from protocol.

## Installation

The paper was produced with Python 3.14 and the exact package versions in `requirements.txt`. Any x86 laptop or desktop is enough for the tests and the re-analysis. A new measurement needs a readable CPU package energy counter (the Energy Meter Interface on Windows, RAPL in sysfs on Linux) and, for the GPU part, an NVIDIA GPU with NVML. Without a validated sensor the code records energy as *not measured* and decides no hypothesis.

```bash
git clone https://github.com/dspraneeth07/energy-per-flop-dispersion.git
cd energy-per-flop-dispersion
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the paper

All commands start from the repository root. None of them needs an energy sensor: the statistics are recomputed from
the raw measurement windows saved in `results/`.

**Install check** (111 tests)

```bash
python -m pytest tests -q
```

**Preregistration hashes** (recomputes both recorded SHA-256 digests)

```bash
python verify_preregistration.py
```

**Statistics of the primary session** (recomputes ratios, intervals and model errors from the saved raw power traces)

```bash
cd src
python -m jouleledger.cli reanalyze --folder ../results/cpu-session-2
```

**Tables, figures and in-text numbers** (rewrites the tables, figures and generated LaTeX in `paper/`)

```bash
cd paper
python generate.py
```

To rebuild the PDF from the LaTeX source (TMLR style files are included):

```bash
cd paper/tmlr
pdflatex -jobname=paper "\def\PREPRINT{1}\input{main}"
bibtex paper
pdflatex -jobname=paper "\def\PREPRINT{1}\input{main}"
pdflatex -jobname=paper "\def\PREPRINT{1}\input{main}"
```

## Running a new measurement

Energy values depend on the processor, its firmware and everything else running at the time, so a new session on
different hardware gives different numbers. The protocol, the statistics and the decision rules stay the same.

**Detect hardware and energy sensors**

```bash
cd src
python -m jouleledger.cli detect
```

**Run a CPU session (about 40 minutes on an otherwise idle machine)**

```bash
cd src
python -m jouleledger.cli run --config ../config.yaml --out ../results/my-session
```

**Run the GPU session**

```bash
cd src
python -m jouleledger.cli run --config ../config.gpu.yaml --out ../results/my-gpu-session
```

`notebooks/` contains the notebooks used to run the sessions on hosted hardware; they call the same package.

## Repository structure

```
energy-per-flop-dispersion/
├── src/                       # experiment code
│   └── jouleledger/           # experiment pipeline; `cli.py` is the entry point
├── shared/                    # measurement and accounting modules used by the experiment
├── tests/                     # unit and end-to-end tests (no energy sensor needed)
├── results/                   # every session: raw energy windows, records, analysis and figures
├── paper/                     # paper.pdf, LaTeX source and the scripts that generate its numbers
├── notebooks/                 # notebooks used to run sessions on hosted hardware
├── PREREGISTRATION.md         # protocol; the FROZEN block was fixed before the confirmatory run
├── PREREGISTRATION_GPU.md     # protocol for the GPU session
├── config.yaml                # preregistered configuration (hashed with the frozen block)
├── metadata.yaml              # recorded hashes and run provenance
├── verify_preregistration.py  # recomputes the preregistration hashes
└── requirements.txt           # exact package versions used for the paper
```

## Preregistration

The hypotheses, decision rules, sample size and analysis were written down before the confirmatory session. The block
between `FROZEN:BEGIN` and `FROZEN:END` in the preregistration, together with its configuration file, is hashed with
SHA-256 (line endings normalised to LF):

| Files | SHA-256 |
|---|---|
| `PREREGISTRATION.md` + `config.yaml` | `62e6d47662bec2dcfb41d21caf9b381a9111bfc1891c7f2720a710cfddf05927` |
| `PREREGISTRATION_GPU.md` + `config.gpu.yaml` | `5f83b7bf47184006df71d30101f4d9608eb22a1e89319b99ce80ec4ff1c43168` |

`python verify_preregistration.py` recomputes these digests. A full run refuses to start if either file has changed.
Deviations from the protocol are listed in the paper's appendix.

## What reproduces exactly

| Output | Reproducible? |
|---|---|
| Statistics, intervals and verdicts | Exactly, from the saved raw windows (bootstrap seeds are fixed) |
| FLOP, byte and erasure counts | Exactly, given the seeds and the pinned library versions |
| Tables, figures and numbers in the paper | Exactly, from the saved session files |
| Energy readings | No: they depend on the machine and its load, and a new session produces new values |

## Citation

```bibtex
@misc{reddy2026energy,
  author = {Dhadi Sai Praneeth Reddy},
  title  = {Energy per FLOP Is Not Constant: Measured Dispersion Across FLOP-Matched Training Workloads},
  year   = {2026},
  url    = {https://github.com/dspraneeth07/energy-per-flop-dispersion}
}
```

A machine-readable version is in `CITATION.cff`.

## License

The code is released under the Apache License 2.0 (see `LICENSE`). The paper, figures and documentation are released
under CC BY 4.0.

## Contact

Questions about the code or the paper are welcome as GitHub issues or by email to dspraneeth07@gmail.com.
