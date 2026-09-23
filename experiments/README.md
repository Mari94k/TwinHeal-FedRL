# Experiments

Run the complete evaluation from the repository root:

```bash
python experiments/run_all.py
```

The runner loads `configs/default.json`, trains/evaluates the configured methods, writes raw and seed-level CSV files to `results/`, and writes comparison figures to `figures/`.

The nominal comparison uses matched held-out scenario streams for all methods within each training seed. Robustness and forecast-quality experiments use the same trained policies and controlled simulator changes.
