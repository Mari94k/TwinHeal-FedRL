# TwinHeal-FedRL

TwinHeal-FedRL is a simulation-based research implementation for studying self-healing fog networks using federated deep reinforcement learning, graph-aware state representations, and digital-twin forecast assistance.

## Current scope

The repository contains the executable implementation used for the current manuscript experiments. The simulator models three heterogeneous fog sites with 12 nodes per site and evaluates incident-recovery policies for node failure, load surge, link failure, service degradation, and compromised-node scenarios.

The current implementation includes:

- local and centralized DQN baselines;
- federated DQN with weighted FedAvg;
- digital-twin-assisted proactive recovery;
- a graph-aware DQN controller using message passing and target-conditioned graph pooling;
- explicit digital-twin forecast uncertainty / forecast-quality sensitivity;
- topology-sensitive recovery effects;
- matched repeated-seed evaluation;
- controlled robustness checks; and
- Student-t 95% confidence intervals computed from seed-level aggregates.

The digital twin is simulation-based. The current robustness experiments are controlled simulator shifts and should not be interpreted as real-world deployment validation.

## Repository structure

```text
TwinHeal-FedRL/
├── README.md
├── requirements.txt
├── src/
│   └── twinheal_refinement_experiment.py
├── experiments/
│   ├── README.md
│   └── run_all.py
├── configs/
│   └── default.json
├── results/
├── figures/
└── tests/
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Reproduce the experiments

```bash
python experiments/run_all.py
```

The run regenerates the CSV outputs in `results/` and figures in `figures/`.

## Tests

```bash
pytest -q
```

## Evaluation design

The nominal evaluation uses five independent training seeds (2026–2030) and 45 matched evaluation cases per fog site for each method. The controlled robustness checks evaluate increased incident severity, background load, cascade risk, and degraded digital-twin forecast quality. Forecast-quality sensitivity is evaluated at configured quality levels 0.55, 0.70, 0.85, and 0.95. Confidence intervals are calculated from seed-level aggregates using the Student-t distribution.

## Current interpretation

The stricter topology-sensitive experiments are diagnostic rather than final performance claims. In the current configuration, the graph-aware digital-twin-assisted controller does not outperform all simpler learned baselines. This result is retained because it identifies the graph-policy/training stage as the main refinement target and keeps the manuscript aligned with the executable experiments.
