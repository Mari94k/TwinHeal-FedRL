# TwinHeal-FedRL

TwinHeal-FedRL is a simulation-based research implementation for evaluating self-healing policies in heterogeneous fog networks using deep reinforcement learning, graph-aware state representations, federated model aggregation, and digital-twin forecast assistance.

## Implemented scope

The repository models three heterogeneous fog sites with 12 nodes per site. Five incident classes are evaluated: node failure, load surge, link failure, service degradation, and compromised fog node. Recovery decisions use six high-level actions: restart, reroute, repair link, replicate, isolate, and no action.

Implemented learning variants include local DQN, centralized DQN, federated DQN with weighted FedAvg, a flat-state digital-twin-assisted federated DQN, graph-aware federated DQN without digital-twin assistance, and graph-aware digital-twin-assisted federated DQN.

The graph controller uses two message-passing layers followed by target-node, mean, and max pooling. The digital-twin signal is intentionally imperfect and is evaluated under several forecast-quality settings.

## Repository structure

```text
TwinHeal-FedRL/
├── README.md
├── requirements.txt
├── configs/
│   └── default.json
├── src/
│   └── twinheal_refinement_experiment.py
├── experiments/
│   ├── README.md
│   └── run_all.py
├── results/
├── figures/
├── tests/
└── docs/
    └── REPRODUCIBILITY.md
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Reproduce experiments

```bash
python experiments/run_all.py
```

This regenerates the CSV outputs in `results/` and comparison figures in `figures/`.

## Evaluation protocol

The nominal evaluation uses five independent training seeds (2026--2030) and 45 matched held-out cases per fog site for each method. Controlled stress tests cover higher incident severity, higher background load, higher cascade risk, and degraded digital-twin forecast quality. Reported uncertainty is a two-sided Student-t 95% confidence interval computed over seed-level aggregates.

Federated communication is reported as transmitted parameter count and approximate float32 model payload. The payload estimate excludes transport headers, serialization overhead, retransmissions, and compression.

## Current experimental interpretation

The implementation is designed to keep the manuscript aligned with executable experiments. In the current configuration, centralized and local DQN baselines achieve higher nominal recovery performance than the graph-aware digital-twin-assisted federated controller. The repository therefore reports the observed trade-offs directly rather than assuming that additional graph or digital-twin components necessarily improve performance.

## Tests

```bash
pytest -q
```

 and keeps the manuscript aligned with the executable experiments.
