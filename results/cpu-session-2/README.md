# CPU session 2, primary

RAPL package energy, high process priority after Amendment 2. Run on 2026-11-08.

| | |
|---|---|
| Dispersion D_J | 94.4, 95% interval 78.1 to 119 |
| Reference-kernel CV | 0.165 (limit 0.10) |
| Median foreign load | 3.62 cores |
| Session quality | Invalid: reference-kernel CV 0.165 exceeds 0.10 |
| Hypothesis verdict | `LIMITED_BY_INSTRUMENTATION` |
| Energy source | `measured_windows_emi_rapl_pkg` |

| File | Contents |
|---|---|
| `metrics.json` | Every number of the session: dispersion, pairs, ledger models, uncertainty, ablations, hypotheses and provenance |
| [`figures/`](figures/) | Figures, raw power samples and run log |
| [`paper/`](paper/) | `numbers.tex` for this session |

The raw data's SHA-256 is recorded in `metrics.json`; `reanalyze` refuses to run if it does not match.

Part of [GAI-001](../../../README.md). Problem card: [GAI-001](../../../PROBLEM.md).
