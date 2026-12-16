# Parity Supervision as a Driver of Generalization in Quantum Generative Modeling

[![Best Paper Award, 2nd place, IEEE Quantum Week 2026](https://img.shields.io/badge/IEEE%20Quantum%20Week%202026-Best%20Paper%20Award%2C%202nd%20place-5B2A86)](#news)
[![arXiv](https://img.shields.io/badge/arXiv-2605.10258-B31B1B)](https://arxiv.org/abs/2605.10258)
[![reproduce](https://github.com/eybmits/iqp-generative-modeling/actions/workflows/test.yml/badge.svg)](https://github.com/eybmits/iqp-generative-modeling/actions/workflows/test.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

> 🏆 **Best Paper Award, 2nd place, QGDD track (Quantum–GenAI Co-Design &
> Co-Discovery) at IEEE Quantum Week 2026.** ([See the certificate](#news))

**Markus Baumann, Daniel Hein, Steffen Udluft, Tobias Rohe, Claudia Linnhoff-Popien, Jonas Stein**

**[Paper (arXiv)](https://arxiv.org/abs/2605.10258)** ·
[Reproduction guide](docs/reproduce.md) ·
[Protocol](docs/protocol.md) ·
[Additional results](docs/results.md) ·
[Corrections](docs/corrections.md)

A good generative model does more than copy its training data: it also produces
valid, high-quality samples that it has never seen. This project shows that *how* a
quantum generative model is trained can matter as much as its circuit. Training an
IQP quantum circuit to match the **parity statistics** of the data, instead of the
probabilities of individual bitstrings, improves generalization in the tested
regimes, without extra qubits or a deeper circuit. The repository contains the
code, the per-dataset results, and the statistical audits behind every number
below.

## News

- **IEEE Quantum Week 2026:** The paper received the **Best Paper Award, 2nd place**,
  in the QGDD track (Quantum–GenAI Co-Design & Co-Discovery); see the
  [official list of best papers](https://qce.quantum.ieee.org/2026/wp-content/uploads/sites/13/2026/08/QCE26-Best-Papers-v19.pdf).

<p align="center">
  <a href="assets/best-paper-award-certificate.jpg">
    <img src="assets/best-paper-award-certificate.jpg" width="560"
         alt="Certificate: 2026 IEEE Quantum Week, Best Paper Award, Track QGDD, Parity Supervision as a Driver of Generalization in Quantum Generative Modeling, 2nd place, presented to Markus Baumann, Daniel Hein, Steffen Udluft, Tobias Rohe, Claudia Linnhoff-Popien and Jonas Stein. Signed by Hausi Müller, Andrea Delgado, Silvia Zorzetti and Robert Wille.">
  </a>
</p>
<p align="center"><em>Best Paper Award certificate, 2026 IEEE Quantum Week, QGDD track, 2nd place.</em></p>

## At a glance

- **The question.** A quantum circuit sees 200 samples from a distribution over
  12-bit strings. Can it learn to put probability on valid, high-scoring strings
  that never appeared in those samples?
- **The idea.** Train the circuit to match *parity moments* of the data: for
  random subsets of bits, the average parity (+1 when an even number of the chosen
  bits are 1, −1 when odd). The baseline instead matches the probability of each
  bitstring (probability MSE). Circuit, data, and starting angles are identical;
  only the training signal changes.
- **The result.** In the tested 36- to 66-parameter circuits, parity supervision
  lowers the exact KL divergence to the target by **6.8% to 46.3%** compared with
  independently tuned MSE, and all four improvements are significant after
  correction. In the 36-parameter comparison it also recovers slightly more of the
  unseen high-scoring states. Tuned MSE remains better in the two smallest
  circuits.

**Central finding.** The generalization benefit of parity supervision depends on
the combination of the target distribution (β), the IQP architecture and its
expressivity (for example ring radii 2, 3, 4, …), and the training objective
(parity-moment loss versus probability MSE). Within suitable tested regimes,
parity supervision improves generalization while keeping the IQP architecture
fixed.

## Why it matters

- **The training objective is a design lever.** Replacing MSE with a parity-moment
  loss improves an existing IQP model without additional qubits, greater circuit
  depth, or a new architecture.
- **It measures generalization, not memorization.** Models are judged by their
  exact KL divergence to the full target and by how many valid, high-scoring
  states they would generate that were absent from the training data.
- **It points to a mechanism.** The paper's circuit-free spectral reconstruction
  suggests that matched parity moments already carry information from the observed
  samples to structurally compatible unseen states.
- **It says when it works.** The benefit depends on aligning the target's spectral
  structure, the circuit's expressivity, and the objective. The results map
  favorable tested regimes rather than a universal parameter-count threshold.
- **It is built to be checked.** Settings are selected on development datasets and
  then tested on separate confirmation cohorts of 120 fresh paired datasets.
  Paired models share training data and initial angles, intervals are corrected
  for multiple comparisons, and per-seed metrics, protocols, lock files, and audit
  scripts are included. CI runs the tests and small versions of every pipeline on
  each push.

## How it works

1. **Target.** Even-parity 12-bit strings with probability proportional to
   `exp(β · score)`, where the score is the longest internal run of zeros bracketed
   by ones; β = 0.9. Each dataset has 200 training samples.
2. **Model.** An IQP circuit `H^n · ∏ RZZ(θ_ij) · H^n` with one trainable angle per
   coupling on a ring. The ring radius sets the connectivity, from 12 parameters
   (nearest neighbors) to 66 (every pair). The circuit can only output even-parity
   strings.
3. **Training signal.** The parity loss compares model and data parities on 512
   randomly sampled bit subsets. The baseline is probability MSE over the valid
   strings. Both train for 600 Adam updates, with settings selected by validation
   likelihood.
4. **Evaluation.** Exact forward KL to the target (lower is better), and
   *unseen-elite recovery*: the expected share of valid strings in the top 10% of
   scores, absent from training, that the model finds within 1,000 samples.

The full definitions are in the [protocol](docs/protocol.md).

## Key results

### Parity supervision versus MSE across circuit sizes

Lower mean exact KL is better. Parity and MSE settings are selected independently
using validation likelihood; each paired comparison shares training data and
initial angles. 120 paired datasets per circuit.

| Parameters | Parity KL | Tuned MSE KL | Mean KL reduction | Better after correction |
|---:|---:|---:|---:|---|
| 12 | 0.778380 | 0.763016 | −2.0% | MSE |
| 24 | 0.467443 | 0.437073 | −6.9% | MSE |
| 36 | **0.353250** | 0.379048 | 6.8% | Parity |
| 48 | 0.372160 | 0.464213 | 19.8% | Parity |
| 60 | 0.412423 | 0.571549 | 27.8% | Parity |
| 66 | 0.429218 | 0.798880 | 46.3% | Parity |

The 36-parameter parity model has the lowest mean KL overall. Intervals use
Bonferroni correction across all 12 comparisons;
[full architecture results](docs/parameter-ladder.md) include controls with
matched learning rates.

### Seven-objective ablation

Parity is the best of all seven tested losses at 36, 48, and 66 parameters: it
significantly outperforms every alternative after correction for 24 paired
comparisons, and it has the lowest observed standard deviation and 95th-percentile
KL across 120 paired datasets. Parity also significantly outperforms MSE in all
four tested architectures.

120 new paired datasets; 12 qubits, β = 0.9, 200 training observations and 600
updates, with matched initial gradient norms and equal learning-rate searches.
Lower mean exact KL is better.

| Loss | 36 parameters | 48 parameters | 60 parameters | 66 parameters |
|---|---:|---:|---:|---:|
| Parity | **0.3468** | **0.3639** | 0.4662 | **0.4157** |
| MSE / Brier | 0.3774 | 0.4420 | 0.5663 | 0.7782 |
| NLL | 0.4068 | 0.4640 | 0.5232 | 0.5186 |
| Spherical | 0.4296 | 0.4468 | **0.4578** | 0.4516 |
| Hellinger² | 1.0704 | 1.0527 | 1.0614 | 1.0290 |
| Jensen–Shannon | 1.2571 | 1.1770 | 1.1360 | 1.1152 |
| Total variation | 1.9271 | 1.6858 | 1.5638 | 1.5178 |

These findings apply to the tested target and training protocol. At 60 parameters,
spherical has the lowest mean KL and parity has seven runs with KL > 1; parity's
superiority over NLL and spherical remains unresolved there.

[Per-seed results](results/objective-ladder/confirm/metrics.csv) ·
[Paired statistics](results/objective-ladder/confirm/summary.json) ·
[Reproduction](docs/reproduce.md#seven-objective-architecture-extension)

### Comparison with classical baselines

36-parameter IQP circuit, 120 paired datasets. The IQP-parity model has lower KL
than each of the four classical baselines on all 120 datasets.

| Model | Parameters | Mean exact KL | Unseen-elite recovery (1,000 samples) |
|---|---:|---:|---:|
| **IQP, parity loss** | 36 | **0.360405** | **0.425516** |
| IQP, MSE (tuned learning rate) | 36 | 0.386771 | 0.412756 |
| IQP, MSE (matched learning rate) | 36 | 0.394327 | 0.409947 |
| Transformer | 9,057 | 0.890017 | 0.267116 |
| Sparse Ising, parity loss | 36 | 1.095551 | 0.283863 |
| Dense Ising, likelihood | 78 | 1.100497 | 0.281891 |
| MaxEnt | 512 | 2.493116 | 0.139230 |

[Classical comparison](docs/loss-advantage.md) contains model settings and paired
intervals.

The IQP architecture has a built-in advantage for this target: its pairwise
H–RZZ–H circuit guarantees even-parity outputs for every parameter setting,
without having to learn the constraint or discard invalid samples. This alignment
with the target support is part of the advantage over the unrestricted classical
baselines. The [support ablation](docs/supplementary-controls.md) examines
classical models given the same constraint explicitly. This structural advantage
is separate from the parity-versus-MSE result, where both IQP models already
enforce the same support.

## Limitations

- The results cover this synthetic target and the tested 12-qubit architecture
  family. Tuned MSE performs better in the 12- and 24-parameter comparisons.
- IQP circuits enforce even parity, while the four classical baselines above model
  all bitstrings. When classical models also use this support constraint, dense
  Ising and the prefix Transformer achieve lower KL than IQP-parity; see
  [models with explicit parity support](docs/supplementary-controls.md).
- Training uses exact classical simulation. These results do not establish a
  computational speedup, finite-shot training performance, or performance on
  real-world data.

**Relationship to the paper.** Additional validation across architectures and
values of β refines the paper's claims, and the code does not reproduce the paper's
figures one-to-one; see
[Post-publication refinement](docs/corrections.md#post-publication-refinement).

## Installation

Use Python 3.13:

```bash
git clone https://github.com/eybmits/iqp-generative-modeling.git
cd iqp-generative-modeling
python3.13 -m venv .venv
source .venv/bin/activate
```

On Linux, install CPU-only PyTorch before installing the package:

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
```

Install the package and test dependencies on all platforms:

```bash
python -m pip install '.[test]'
```

## Reproduction

Run the architecture comparison and the classical comparison from the repository root:

```bash
python -m iqp_repro.parameter_ladder confirm \
  --protocol protocols/parameter-ladder-confirmation.json \
  --out runs/ladder/confirmation --jobs 3
python scripts/confirm_loss_advantage.py \
  --protocol protocols/loss-advantage-confirmation.json \
  --out runs/classical-comparison --jobs 3
```

Each command uses a separate cohort of 120 datasets and saves per-model metrics,
summary statistics and resumable checkpoints. Both benchmarks use 12 qubits,
beta = 0.9 and 200 training observations per dataset. The main models train for
600 Adam updates. Run the tests with `python -m pytest -q`.

See [Reproduction](docs/reproduce.md) for setting selection, audits and optional plots.

## Repository map

| Path | Contents |
|---|---|
| [src/iqp_repro](src/iqp_repro/) | The package: IQP simulation, losses, classical baselines, and experiment runners. |
| [protocols](protocols/) | JSON protocols for each study. |
| [results](results/) | Saved per-dataset metrics, summaries, locks, and validation records. |
| [scripts](scripts/) | Confirmation runners, audits, and plotting. |
| [docs](docs/) | Protocol, additional results, controls, reproduction, and corrections. |
| [tests](tests/) | The pytest suite. |
| [assets](assets/) | The award certificate shown above. |

## Cite

If you use this software or reproducibility package, please cite the paper.
[CITATION.cff](CITATION.cff) contains the machine-readable citation.

```bibtex
@article{baumann2026parity,
  title = {Parity Supervision as a Driver of Generalization in Quantum Generative Modeling},
  author = {Baumann, Markus and Hein, Daniel and Udluft, Steffen and Rohe, Tobias
            and Linnhoff-Popien, Claudia and Stein, Jonas},
  year = {2026},
  eprint = {2605.10258},
  archivePrefix = {arXiv},
  doi = {10.48550/arXiv.2605.10258}
}
```

## License

[MIT](LICENSE)
