# Reproducibility Notes

- Configuration source: `configs/default.json`.
- Fog sites: 3.
- Nodes per site: 12.
- Training seeds: 2026, 2027, 2028, 2029, 2030.
- Nominal evaluation: 45 held-out cases per site and seed.
- Robustness evaluation: 30 cases per site and seed for each stress condition.
- Forecast-quality sensitivity: 0.55, 0.70, 0.85, and 0.95.
- Compared methods use the same deterministic held-out scenario stream for a given training seed.
- Confidence intervals are computed from seed-level aggregates using the two-sided Student-t distribution.
- The digital twin is a controlled simulator; the study does not claim production-network or hardware-in-the-loop validation.
- Communication cost is approximate float32 model payload and does not include protocol-level overhead.

