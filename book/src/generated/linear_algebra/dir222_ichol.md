| Matrix | CG, no preconditioner: library / SciPy | CG + Jacobi: library / SciPy | CG + IC(0) (stored entries) | CG + MIC(0) | CG + IC(2) | CG + ICT(10⁻², 15) | CG + ICT(10⁻³, 30) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2-D Laplacian, 60 × 60 | 200 / 200 | 200 / 200 | 67 (3.0n) | 41 (3.0n) | 34 (4.9n) | 34 (4.9n) | 16 (11.0n) |
| 2-D Laplacian, 100 × 100 | 296 / 296 | 296 / 296 | 90 (3.0n) | 51 (3.0n) | 48 (4.9n) | 48 (4.9n) | 22 (11.4n) |
| anisotropic 2-D (coupling ratio 100), 80 × 80 | 458 / 458 | 458 / 458 | 39 (3.0n) | 39 (3.0n) | 31 (4.9n) | 44 (2.0n) | 20 (11.0n) |
| 3-D Laplacian, 20³ | 91 / 91 | 91 / 91 | 34 (3.9n) | 30 (3.9n) | 19 (10.8n) | 23 (6.6n) | 16 (14.8n) |
