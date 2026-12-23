# Inheritance / mutation ablation — 2026-12-23

Separate validation-only nonlinear benchmark: sin(3*x1)cos(3*x2); 1,200 train, 300 validation rows from data seed 42. The original multiplication benchmark, quality gate, and dependencies are unchanged. No held-out rows were generated or used.

Predeclared: 5 paired optimizer seeds, widths 8/16/32, 3 generations, 2,000 full-batch Adam updates per width/generation, validation every 25 updates. Four groups each receive 90,000 updates (18,000 per seed) and 720 validation checks per seed. The width-weighted update count is 336,000 per seed. This matches the main gradient-work proxy, not identical wall time: mutation and optimizer reset have additional small overhead. All groups share generation-0 weights. Median mutation gain over inheritance alone must be at least 10% to meet the hypothesis. No tuning after the measurements.

| Seed | Independent restarts | Inherit elite weights | Inherit + fixed mutation (σ=.05) | Continuous Adam |
|---:|---:|---:|---:|---:|
| 42 | 0.00107304577 | 0.000853649794 | 0.000742420852 | 0.000784463487 |
| 123 | 0.00166118431 | 0.000361728094 | 0.000510462934 | 0.000220531736 |
| 456 | 0.00125612303 | 0.000385167314 | 0.000361329427 | 0.000246621069 |
| 789 | 0.00119767648 | 0.000423214699 | 0.000481950224 | 0.000156815284 |
| 2026 | 0.00151147457 | 0.000324277105 | 0.000350530599 | 0.000187670247 |
| Median | 0.00125612303 | 0.000385167314 | 0.000481950224 | 0.000220531736 |

## Findings

- Inheriting weights beats independent restarts on all 5 paired seeds (69.3% lower median MSE).
- Fixed mutation does **not** meet the predeclared criterion: median error increases 25.1% versus inheritance without mutation; 2/5 paired wins.
- Uninterrupted Adam gives the lowest median MSE, 82.4% below independent restarts, and beats inheritance on 5/5 seeds. Mutation beats continuous Adam on 1/5 seeds. This shows why longer gradient training must be controlled for before claiming a benefit from neuroevolution.
- Only one data split and a fixed mutation scale are evaluated; no general claim about evolutionary algorithms is justified. Next: a new predeclared experiment comparing adaptive mutation and selection to uninterrupted Adam at matched gradient and inference budgets, with a separate split sensitivity check.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/evolution_ablation.py --workers 1
python -m unittest discover -s tests -p test_evolution_ablation.py -v
```

The experiment writes a JSON file with all 180 candidate stages, metric checks, configuration, and seed-level outcomes. Observed environment: Python 3.12.16, NumPy 2.3.5 (local version differs from pinned CI); four worker processes, wall time 29.01 s. Parallel per-run timing is descriptive only, not a strict performance benchmark. Source baseline: train.py blob 7aa7aaa991cb4e82960a0b000c086309e4481ba2. Seven new regression tests passed locally. No CI result is asserted here.
