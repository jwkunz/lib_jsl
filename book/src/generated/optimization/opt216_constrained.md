| Method and problem | Library: distance from the optimum | SciPy: distance from the optimum |
|---|---:|---:|
| COBYLA: x₀x₁ on the half disc, from (1, 1) | 8e-1 (85 evaluations) | 1e0 (21 evaluations) |
| COBYQA: x₀x₁ on the half disc, from (1, 1) | 5e-9 (37 evaluations) | 8e-9 (37 evaluations) |
| SLSQP: x₀x₁ on the half disc, from (1, 1) | 7e-1 (2 iterations) | 7e-1 (2 iterations) |
| trust-constr: x₀x₁ on the half disc, from (1, 1) | 6e-8 (234 iterations) | 1e-8 (36 iterations) |
| COBYLA: Rosenbrock in the disc x² + y² ≤ 1.5 | 5e-2 (1000 evaluations) | 5e-2 (1000 evaluations) |
| … with up to 10 000 evaluations | 1e-9 (1367 evaluations) | 2e-9 (1304 evaluations) |
| COBYQA: Rosenbrock in the disc x² + y² ≤ 1.5 | 6e-9 (100 evaluations) | 9e-9 (110 evaluations) |
| SLSQP: Rosenbrock in the disc x² + y² ≤ 1.5 | 2e-9 (25 iterations) | 2e-9 (29 iterations) |
| trust-constr: Rosenbrock in the disc x² + y² ≤ 1.5 | 4e-7 (254 iterations) | 5e-7 (137 iterations) |
| COBYQA: HS071 (4 variables, 1 equality, 9 inequalities) | 8e-9 (58 evaluations) | 5e-9 (53 evaluations) |
| SLSQP: HS071 (4 variables, 1 equality, 9 inequalities) | 5e-6 (6 iterations) | 3e-8 (17 iterations) |
| trust-constr: HS071 (4 variables, 1 equality, 9 inequalities) | 2e-6 (228 iterations) | 4e-7 (301 iterations) |
