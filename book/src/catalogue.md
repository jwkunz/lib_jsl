# Catalogue of algorithms

This catalogue lists everything the library implements, grouped by subject. Use it to find
where an algorithm lives, to see the neighbours of the one you are studying, or to plan a path
through the book. It describes the current release and is updated whenever an algorithm is
added; the [changelog](https://github.com/jwkunz/lib_jsl/blob/main/CHANGELOG.md) records what
changed between releases, and planned work is tracked in
[GitHub issues](https://github.com/jwkunz/lib_jsl/issues).

Book chapters follow the same subjects. Where a chapter has been written, its crate heading
links to it; the integration chapter is the first. For the precise types, functions and
parameters, follow the API reference link under each crate.

<div class="catalogue">

The library implements **655 algorithms and components in 23 crates**:

| Subject | Crates | Items |
|---|---|---:|
| [Calculus and analysis](#calculus-and-analysis) | Derivatives, Integration, Interpolation, Root finding, Optimisation, Special functions | 175 |
| [Linear algebra and transforms](#linear-algebra-and-transforms) | Linear algebra, Linear algebra reference, FFTs, FFT reference | 69 |
| [Probability, statistics and learning](#probability-statistics-and-learning) | Random, Statistics, Machine learning | 103 |
| [Signals, information and fields](#signals-information-and-fields) | DSP, Information, Electromagnetics | 204 |
| [Discrete mathematics and geometry](#discrete-mathematics-and-geometry) | Number theory, Graph, Geometry | 81 |
| [Foundations and input/output](#foundations-and-inputoutput) | Core, Utils, Sorting and selection, File IO | 23 |

## Calculus and analysis

Derivatives, integrals, interpolation, equations and optimisation of functions, and the special functions of mathematical physics.

### Derivatives

Numerical differentiation routines for scalar and vector-valued functions.

Crate `lib_jsl_derivatives`: [API reference](../api/lib_jsl_derivatives/index.html) · [book chapter](derivatives/index.md) · 3 items

- [Scalar derivatives (1D)](derivatives/finite-differences.md)
- [Vector derivatives](derivatives/finite-differences.md#gradients-hessians-and-jacobians)
- [Adaptive derivatives with error estimates (Ridders), Jacobians and Hessians](derivatives/adaptive.md)

### Integration

Numerical integration: quadrature, cubature, quasi-Monte Carlo, ODE solvers, boundary value problems and PDEs.

Crate `lib_jsl_integration`: [API reference](../api/lib_jsl_integration/index.html) · [book chapter](integration/index.md) · 30 items

- [Integrator trait (1D)](integration/index.md#in-the-library)
- [Adaptive Gauss-Kronrod (G7-K15)](integration/gauss-kronrod.md)
- [Adaptive trapezoid](integration/newton-cotes.md#the-adaptive-trapezoid-rule)
- [Dormand-Prince](integration/runge-kutta.md#error-estimation-with-embedded-pairs)
- [Midpoint](integration/newton-cotes.md#the-midpoint-rule)
- [Sample-point helpers (grid points, panel midpoints)](integration/newton-cotes.md#implementation)
- [Monte Carlo](integration/monte-carlo.md)
- [Runge-Kutta](integration/runge-kutta.md)
- [Simpson's 1/3 rule](integration/newton-cotes.md#simpsons-rules)
- [Trapezoidal](integration/newton-cotes.md#the-trapezoid-rule)
- [Complex path integrals](integration/contour-integration.md)
- [Gauss-Legendre, Gauss-Hermite and Gauss-Laguerre quadrature](integration/gaussian-quadrature.md)
- [Tanh-sinh quadrature](integration/tanh-sinh.md)
- [Vector-valued adaptive quadrature (quad_vec)](integration/vector-weighted.md)
- [Weighted quadrature: oscillatory, Fourier, algebraic-logarithmic, Cauchy principal value](integration/vector-weighted.md#weighted-integrals)
- [Filon-Clenshaw-Curtis quadrature for oscillatory integrals](integration/vector-weighted.md#weighted-integrals)
- [Romberg integration](integration/romberg.md)
- [Sampled-data rules: trapezoid, Simpson, Romberg, cumulative integrals](integration/sampled-data.md)
- [Multidimensional cubature](integration/cubature.md)
- [Quasi-Monte Carlo integration](integration/monte-carlo.md#randomised-quasi-monte-carlo)
- [Stiff ODE solvers (BDF, Rosenbrock)](integration/stiff-ode.md)
- [Radau IIA (order 5)](integration/radau-lsoda.md#radau-iia)
- [LSODA: Adams/BDF with automatic stiffness switching](integration/radau-lsoda.md#switching-on-stiffness)
- [Dense output and event location](integration/radau-lsoda.md#dense-output-and-events)
- [Explicit RK45 and DOP853 with backward integration and per-component tolerances](integration/radau-lsoda.md#explicit-methods-rk45-and-dop853)
- [Sparse Jacobians for stiff systems (grouped finite differences, sparse LU)](integration/radau-lsoda.md#sparse-jacobians)
- [Boundary value problems (shooting, collocation)](integration/boundary-value-problems.md)

#### Partial differential equations

- [Finite difference methods](integration/finite-differences.md)
- [Finite element methods](integration/finite-elements.md)
- [Spectral methods](integration/spectral-methods.md)

### Interpolation

Interpolation in one to N dimensions: splines, rational, Chebyshev, Fourier and radial basis functions.

Crate `lib_jsl_interpolation`: [API reference](../api/lib_jsl_interpolation/index.html) · [book chapter](interpolation/index.md) · 53 items

- [Interpolation trait](interpolation/index.md#in-the-library)

#### 1D

- [Linear](interpolation/splines.md#linear-interpolation)
- [Natural cubic spline](interpolation/splines.md#cubic-splines)
- [Polynomial](interpolation/polynomial.md#newtons-divided-differences)
- [PCHIP](interpolation/splines.md#cubic-hermite-interpolation)
- [Akima](interpolation/splines.md#cubic-hermite-interpolation)
- [Cubic basis (Catmull-Rom)](interpolation/splines.md#cubic-hermite-interpolation)
- [AAA](interpolation/rational.md#the-aaa-algorithm)
- [Prony's method](interpolation/trigonometric.md#pronys-method)
- [Padé approximants](interpolation/rational.md#padé-approximants)
- [Floater-Hormann](interpolation/rational.md#floater-hormann-interpolation)
- [Bulirsch-Stoer rational interpolation](interpolation/rational.md#bulirsch-stoer-rational-interpolation)
- [Fourier 1D](interpolation/trigonometric.md#trigonometric-interpolation)
- [Chebyshev approximations](interpolation/polynomial.md#chebyshev-series)
- [Lagrange interpolant](interpolation/polynomial.md#the-barycentric-formula)
- [Savitzky-Golay](interpolation/savitzky-golay.md)
- [B-splines of any degree: evaluation, derivatives, antiderivatives, integrals](interpolation/b-splines.md#the-b-spline-basis)
- [Interpolating splines with not-a-knot, natural, clamped, periodic or given-derivative ends](interpolation/b-splines.md#interpolation-and-end-conditions)
- [Least-squares splines on given knots; parametric spline curves](interpolation/b-splines.md#least-squares-splines)
- [Cubic smoothing spline with generalised cross-validation](interpolation/b-splines.md#smoothing-splines)
- [Piecewise polynomials (`PPoly`): derivatives, antiderivatives, integrals and roots](interpolation/piecewise-scattered.md#piecewise-polynomials)
- [Cubic Hermite spline from values and slopes](interpolation/piecewise-scattered.md#hermite-data)
- [Krogh interpolation through values and derivatives](interpolation/piecewise-scattered.md#hermite-data)
- [Modified Akima (makima)](interpolation/piecewise-scattered.md#akima-and-makima)

#### 2D

- [Nearest](interpolation/grids.md#tensor-products)
- [Bilinear](interpolation/grids.md#tensor-products)
- [Bicubic](interpolation/grids.md#cubic-methods)
- [Lanczos](interpolation/grids.md#interpolation-as-convolution)
- [Cubic basis](interpolation/grids.md#cubic-methods)
- [All-phase](interpolation/grids.md#interpolation-as-convolution)
- [Radial basis functions](interpolation/scattered.md#radial-basis-functions)
- [Fourier 2D](interpolation/grids.md#accuracy)
- [Tensor-product interpolating splines (`RectBivariateSpline`)](interpolation/piecewise-scattered.md#tensor-product-splines)
- [Piecewise linear on a Delaunay triangulation](interpolation/piecewise-scattered.md#scattered-data-on-a-triangulation)
- [Piecewise linear interpolation of scattered data in any dimension (`LinearNdInterpolator`)](geometry/hulls-nd.md#implementation)
- [Clough-Tocher C¹ interpolation with global gradient estimation](interpolation/piecewise-scattered.md#scattered-data-on-a-triangulation)
- [Nearest neighbour for scattered points; `griddata`](interpolation/piecewise-scattered.md#scattered-data-on-a-triangulation)

#### 3D

- [Nearest](interpolation/grids.md#tensor-products)
- [Trilinear](interpolation/grids.md#tensor-products)
- [B-spline](interpolation/grids.md#cubic-methods)
- [Cubic Lagrangian](interpolation/grids.md#cubic-methods)
- [Fourier 3D](interpolation/grids.md#accuracy)
- [Shepard's inverse distance weighting](interpolation/scattered.md#shepards-inverse-distance-weighting)

#### ND

- [Grid data](interpolation/grids.md#tensor-products)
- [Nearest](interpolation/grids.md#tensor-products)
- [Cubic basis](interpolation/grids.md#cubic-methods)
- [Radial basis functions in any dimension, with polynomial tails and smoothing](interpolation/piecewise-scattered.md#radial-basis-functions-in-any-dimension)
- [Smoothing splines with automatic knots (FITPACK's `curfit`: `make_splrep`, `generate_knots`)](interpolation/fitpack.md#placing-the-knots)
- [Periodic smoothing splines (FITPACK's `percur`)](interpolation/fitpack.md#periodic-splines-and-smoothing-surfaces)
- [Smoothing spline surfaces for scattered data (`bisplrep`)](interpolation/fitpack.md#periodic-splines-and-smoothing-surfaces)
- [Least-squares spline surfaces on given knots (`LSQBivariateSpline`)](interpolation/fitpack.md#periodic-splines-and-smoothing-surfaces)
- [Smoothing parametric spline curves (FITPACK's `parcur`: `make_splprep`)](interpolation/fitpack.md)
- [Bernstein-basis piecewise polynomials (`BPoly`, `from_derivatives`)](interpolation/fitpack.md#the-bernstein-basis)

### Root finding

Root finding: bracketing methods, Brent, Newton, polynomial roots and nonlinear systems.

Crate `lib_jsl_root_finding`: [API reference](../api/lib_jsl_root_finding/index.html) · [book chapter](root_finding/index.md) · 13 items

- [Bracketing](root_finding/bracketing.md#finding-a-bracket)
- [Bisection](root_finding/bracketing.md#bisection)
- [Secant method](root_finding/newton.md#the-secant-method)
- [False position method](root_finding/bracketing.md#false-position-and-the-illinois-modification)
- [Ridders' method](root_finding/bracketing.md#ridders-method)
- [Van Wijngaarden-Dekker-Brent](root_finding/bracketing.md#brents-method)
- [Newton-Raphson](root_finding/newton.md#newtons-method)
- [Polynomial roots](root_finding/polynomial-roots.md)
- [Nonlinear systems (Newton, Broyden)](root_finding/nonlinear-systems.md)
- [Jacobian-free Newton-Krylov (`newton_krylov`)](root_finding/nonlinear-systems.md#jacobian-free-newton-krylov)
- [Halley's method](root_finding/halley-fixed-point.md)
- [Fixed points by Steffensen's method (`fixed_point`)](root_finding/halley-fixed-point.md)
- [MINPACK's Levenberg-Marquardt (`leastsq`, `root_lm`)](optimization/milp-tnc.md#minpacks-levenberg-marquardt)

### Optimisation

Optimisation algorithms including gradient-based, gradient-free, and stochastic methods.

Crate `lib_jsl_optimization`: [API reference](../api/lib_jsl_optimization/index.html) · [book chapter](optimization/index.md) · 37 items

- [Optimisation traits](optimization/index.md#in-the-library)
- [Golden section search](optimization/one-dimensional.md#golden-section-search)
- [Gradient descent](optimization/gradient-methods.md#gradient-descent)
- [Nelder-Mead](optimization/direct-search.md#the-nelder-mead-simplex-method)
- [Newton-Raphson](optimization/newton-quasi-newton.md#newtons-method)
- [Simulated annealing](optimization/stochastic.md#simulated-annealing)
- [Powell's method](optimization/direct-search.md#powells-method)
- [Linear programming](optimization/linear-programming.md)
- [Dynamic programming](optimization/dynamic-programming.md)
- [Nonlinear least squares and curve fitting (Levenberg-Marquardt)](optimization/least-squares.md#the-levenberg-marquardt-method)
- [Quasi-Newton methods (BFGS, L-BFGS)](optimization/newton-quasi-newton.md#bfgs)
- [Nonlinear conjugate gradient](optimization/gradient-methods.md#nonlinear-conjugate-gradients)
- [Constrained optimisation (SQP, augmented Lagrangian)](optimization/constrained.md)
- [COBYLA (derivative-free, linear approximations)](optimization/constrained.md#cobyla-and-trust-constr)
- [SLSQP (sequential least-squares quadratic programming)](optimization/constrained.md#slsqp)
- [COBYQA (derivative-free, quadratic models, bounds and nonlinear constraints)](optimization/constrained.md#cobyqa)
- [trust-constr (Byrd-Omojokun SQP with an interior-point barrier)](optimization/constrained.md#cobyla-and-trust-constr)
- [trust-krylov (GLTR Lanczos trust-region subproblems)](optimization/constrained.md#large-problems-trust-krylov-and-lsmr)
- [Least squares with an LSMR trust-region solver (sparse or matrix-free Jacobians)](optimization/constrained.md#large-problems-trust-krylov-and-lsmr)
- [Simplicial homology global optimisation (`shgo`, Sobol sampling)](optimization/shgo-qap.md#minimisers-on-a-triangulation)
- [Quadratic assignment (Fast Approximate QAP with seeds and randomised starts, 2-opt)](optimization/shgo-qap.md#fast-approximate-qap)
- [L-BFGS-B](optimization/bounded.md#l-bfgs-b)
- [Bounded nonlinear least squares (trust-region reflective) with robust losses](optimization/bounded.md#trust-region-reflective-least-squares)
- [Bounded linear least squares (BVLS) and non-negative least squares (NNLS)](optimization/bounded.md#linear-least-squares-with-bounds)
- [Differential evolution](optimization/stochastic.md#differential-evolution)
- [Particle swarm optimisation](optimization/stochastic.md#particle-swarm-optimisation)
- [Linear sum assignment (shortest augmenting paths)](optimization/assignment-trust-global.md#the-assignment-problem)
- [Trust-region Newton-CG (Steihaug)](optimization/assignment-trust-global.md#trust-region-methods)
- [Dogleg trust-region method](optimization/assignment-trust-global.md#trust-region-methods)
- [Nearly exact trust-region method (Moré-Sorensen)](optimization/assignment-trust-global.md#trust-region-methods)
- [Basin hopping](optimization/assignment-trust-global.md#basin-hopping)
- [Dual annealing (generalised simulated annealing with local search)](optimization/assignment-trust-global.md#dual-annealing)
- [DIRECT-L global optimisation](optimization/assignment-trust-global.md#direct)
- [Brute-force grid search (`brute`)](optimization/brute-isotonic.md)
- [Isotonic regression (pool adjacent violators)](optimization/brute-isotonic.md)
- [Finite-difference gradients and gradient checks (`approx_fprime`, `check_grad`)](optimization/brute-isotonic.md)
- [Bounded least squares by the dogbox method](optimization/milp-tnc.md#dogbox)
- [Mixed-integer linear programming by branch and bound (`milp`)](optimization/milp-tnc.md#branch-and-bound)
- [Truncated Newton with bounds (TNC)](optimization/milp-tnc.md#truncated-newton-with-bounds)

### Special functions

Special functions: gamma, beta, error, Bessel, Airy, elliptic, hypergeometric and zeta functions, orthogonal polynomials.

Crate `lib_jsl_special_functions`: [API reference](../api/lib_jsl_special_functions/index.html) · [book chapter](special_functions/index.md) · 39 items

- [Gamma](special_functions/gamma.md#the-gamma-function)
- [Beta](special_functions/gamma.md#the-beta-function)
- [Factorial](special_functions/gamma.md#factorials-and-binomial-coefficients)
- [Binomial coefficients](special_functions/gamma.md#factorials-and-binomial-coefficients)
- [Incomplete gamma](special_functions/incomplete.md#the-incomplete-gamma-function)
- [Error function](special_functions/incomplete.md#the-error-function)
- [Exponential integrals](special_functions/exponential-integrals.md#exponential-integrals)
- [Incomplete beta](special_functions/incomplete.md#the-incomplete-beta-function)
- [Bessel functions (integer order)](special_functions/bessel.md#bessel-functions-of-integer-order)
- [Bessel functions (fractional order)](special_functions/bessel.md#bessel-functions-of-real-order)
- [Bessel functions (spherical)](special_functions/bessel.md#spherical-bessel-functions)
- [Airy functions](special_functions/bessel.md#airy-functions)
- [Fresnel integrals](special_functions/exponential-integrals.md#fresnel-integrals)
- [Cosine integrals](special_functions/exponential-integrals.md#sine-and-cosine-integrals)
- [Sine integrals](special_functions/exponential-integrals.md#sine-and-cosine-integrals)
- [Dawson's integral](special_functions/incomplete.md#dawsons-integral)
- [Fermi-Dirac integrals](special_functions/zeta.md#fermi-dirac-integrals)
- [Inverse of x log x](special_functions/lambert-w.md#the-inverse-of-x-ln-x)
- [Elliptic integrals](special_functions/elliptic.md#elliptic-integrals)
- [Jacobian elliptic functions](special_functions/elliptic.md#jacobian-elliptic-functions)
- [Hypergeometric functions](special_functions/hypergeometric.md)
- [Statistical functions](special_functions/statistical.md)
- [Orthogonal polynomials (Legendre, Hermite, Laguerre, Chebyshev, Jacobi)](special_functions/orthogonal-polynomials.md#classical-orthogonal-polynomials)
- [Associated Legendre functions and spherical harmonics](special_functions/orthogonal-polynomials.md#associated-legendre-functions-and-spherical-harmonics)
- [Riemann zeta](special_functions/zeta.md#the-riemann-zeta-function)
- [Lambert W](special_functions/lambert-w.md#the-lambert-w-function)
- [Polylogarithm](special_functions/zeta.md#the-polylogarithm)
- [Log-domain functions: logsumexp, softmax, logit and expit, log of the normal CDF, Box-Cox](special_functions/log-domain.md#factoring-out-the-largest-term)
- [Polygamma functions and the multivariate log-gamma function](special_functions/log-domain.md#polygamma-functions-and-friends)
- [Bernoulli and Euler numbers](special_functions/log-domain.md#polygamma-functions-and-friends)
- [Inverse incomplete gamma and beta functions (Halley's method)](special_functions/log-domain.md#inverting-the-incomplete-gamma-and-beta-functions)
- [Faddeeva function and Voigt profile](special_functions/faddeeva-struve-kelvin.md#the-faddeeva-function)
- [Struve functions](special_functions/faddeeva-struve-kelvin.md#struve-functions)
- [Kelvin functions](special_functions/faddeeva-struve-kelvin.md#kelvin-functions)
- [Mathieu functions and characteristic values (periodic and modified, both kinds)](special_functions/wave-functions.md#characteristic-values-as-eigenvalues)
- [Parabolic cylinder functions D_v, V_v and W(a, x)](special_functions/wave-functions.md#parabolic-cylinder-functions-without-cancellation)
- [Spheroidal wave functions: characteristic values, angular functions, radial functions of the first kind](special_functions/wave-functions.md#characteristic-values-as-eigenvalues)
- [Spheroidal radial functions of the second kind (`pro_rad2`, `obl_rad2`)](special_functions/wave-functions.md#radial-functions-of-the-second-kind)
- [Hankel functions](special_functions/faddeeva-struve-kelvin.md#hankel-functions-and-bessel-zeros)
- [Zeros of Bessel functions](special_functions/faddeeva-struve-kelvin.md#hankel-functions-and-bessel-zeros)

## Linear algebra and transforms

Dense and sparse matrix factorisations, solvers and eigenproblems, Fourier transforms, and readable reference implementations of both.

### Linear algebra

Linear algebra in pure Rust: LU, Cholesky, eigensolvers, the SVD and least squares for real and complex matrices, and sparse matrices with direct and Krylov solvers.

Crate `lib_jsl_linalg`: [API reference](../api/lib_jsl_linalg/index.html) · [book chapter](linear_algebra/index.md) · 41 items

- [LU factorisation: solves, inverse, determinant](linear_algebra/lu.md#lu-factorisation)
- [Cholesky factorisation and triangular solves](linear_algebra/cholesky.md)
- [Hermitian eigenproblem (Householder tridiagonalisation, implicit QL)](linear_algebra/eigensolvers.md#hermitian-matrices-tridiagonalisation-and-ql)
- [General eigenproblem (Hessenberg reduction, shifted QR, complex Schur form)](linear_algebra/eigensolvers.md#general-matrices-hessenberg-reduction-and-franciss-algorithm)
- [Singular value decomposition (Golub-Kahan; one-sided Jacobi)](linear_algebra/svd.md)
- [Matrix exponential (scaling and squaring with Padé approximants)](linear_algebra/matrix-equations.md#the-matrix-exponential)
- [Sylvester and Lyapunov equations (Bartels-Stewart)](linear_algebra/matrix-equations.md#the-bartels-stewart-method)
- [Continuous and discrete algebraic Riccati equations (matrix sign function, doubling, Newton)](linear_algebra/matrix-equations.md#riccati-equations)
- [Matrix square root, logarithm and fractional powers (Schur method, inverse scaling and squaring)](linear_algebra/subspaces-norms.md#square-roots-and-logarithms-through-the-schur-form)
- [Pseudoinverse, numerical rank, null space and range bases](linear_algebra/subspaces-norms.md#the-pseudoinverse-and-the-fundamental-subspaces)
- [Matrix norms and condition numbers](linear_algebra/subspaces-norms.md#norms-and-condition-numbers)
- [QR with column pivoting and RQ (LAPACK conventions)](linear_algebra/factorizations.md#qr-with-column-pivoting)
- [Hessenberg and real Schur forms with standardised 2 × 2 blocks](linear_algebra/factorizations.md#the-real-schur-form-and-its-standard-2--2-blocks)
- [Bunch-Kaufman LDLᵀ factorisation](linear_algebra/factorizations.md#bunch-kaufman-pivoting)
- [Polar decomposition](linear_algebra/factorizations.md#polar-decomposition-and-principal-angles)
- [Principal angles between subspaces](linear_algebra/factorizations.md#polar-decomposition-and-principal-angles)
- [General matrix functions (Schur-Parlett)](linear_algebra/factorizations.md#matrix-functions-by-schur-parlett)
- [Symmetric-definite generalised eigenproblems (Cholesky reduction)](linear_algebra/generalized-structured.md#symmetric-definite-pencils-cholesky-reduction)
- [The QZ algorithm and general generalised eigenproblems](linear_algebra/generalized-structured.md#the-qz-algorithm)
- [Structured matrices: Toeplitz, Hankel, circulant, Hadamard, block diagonal, companion, Pascal, Hilbert, Leslie, DFT, convolution, Fiedler](linear_algebra/generalized-structured.md)
- [Toeplitz systems by Levinson recursion](linear_algebra/generalized-structured.md#toeplitz-systems-levinson-recursion)
- [Circulant systems by the FFT](linear_algebra/generalized-structured.md#circulant-systems-the-fft)
- [Banded LU and banded Cholesky solvers](linear_algebra/generalized-structured.md#banded-systems)
- [Real QZ algorithm (real generalised Schur form)](linear_algebra/qz-reordering.md#the-real-qz-algorithm)
- [Reordered Schur forms (`schur(sort=...)`)](linear_algebra/qz-reordering.md#swapping-diagonal-blocks)
- [Reordered generalised Schur forms (`ordqz`)](linear_algebra/qz-reordering.md#swapping-diagonal-blocks)
- [Least squares (pivoted QR, SVD for rank-deficient systems)](linear_algebra/least-squares.md)
- [Sparse storage: COO, CSR and CSC matrices, products and conversions](linear_algebra/sparse.md#storage)
- [Reverse Cuthill-McKee bandwidth-reducing ordering](linear_algebra/sparse.md#ordering-and-fill-in)
- [Sparse LU with partial pivoting (Gilbert-Peierls) and `spsolve`](linear_algebra/sparse.md#algorithm)
- [Krylov solvers: CG, MINRES, GMRES, BiCGSTAB and LSQR with preconditioning](linear_algebra/sparse.md#krylov-subspaces-and-conjugate-gradients)
- [LSMR for damped sparse least squares](optimization/constrained.md#large-problems-trust-krylov-and-lsmr)
- [Approximate minimum-degree ordering on a quotient graph (`minimum_degree`), and the exact one (`minimum_degree_exact`)](linear_algebra/sparse.md#ordering-and-fill-in)
- [COLAMD column ordering for unsymmetric and rectangular matrices, and SYMAMD for symmetric ones](linear_algebra/sparse.md#ordering-and-fill-in)
- [Nested dissection ordering by multilevel graph bisection](linear_algebra/sparse.md#ordering-and-fill-in)
- [Incomplete LU preconditioners: ILU(0) and ILUT](linear_algebra/sparse.md#incomplete-lu-preconditioning)
- [Incomplete Cholesky preconditioners: IC(0) and ICT, with Manteuffel shifts](linear_algebra/sparse.md#incomplete-cholesky-preconditioning)
- [The action of the matrix exponential (`expm_multiply`)](linear_algebra/sparse.md#the-action-of-the-matrix-exponential)
- [Interior eigenvalues by shift-invert Lanczos](linear_algebra/sparse.md#the-lanczos-process-for-eigenvalues)
- [A few eigenvalues and singular values of large matrices (Lanczos with deflation: `eigsh`, `svds`)](linear_algebra/sparse.md#the-lanczos-process-for-eigenvalues)
- [A few eigenvalues of large nonsymmetric matrices (Krylov-Schur Arnoldi: `eigs`, with shift-invert)](linear_algebra/sparse.md#the-arnoldi-process-and-krylov-schur-restarts)
- [LGMRES: restarted GMRES augmented with earlier error approximations](linear_algebra/sparse.md#other-krylov-methods)
- [Complex sparse matrices: storage, products, sparse LU, CG, GMRES and BiCGSTAB](linear_algebra/sparse.md#algorithm)
- [Benchmarks against LAPACK (`ndarray-linalg`)](linear_algebra/index.md#the-production-crate)

### Linear algebra reference

Readable textbook linear algebra algorithms for study, plus a benchmark comparing them with lib_jsl_linalg.

Crate `lib_jsl_linalg_reference`: [API reference](../api/lib_jsl_linalg_reference/index.html) · [book chapter](linear_algebra/index.md#the-reference-crate) · 10 items

- [Gaussian elimination without and with partial pivoting](linear_algebra/lu.md#gaussian-elimination-and-pivoting)
- [Doolittle LU: solves, determinant, inverse](linear_algebra/lu.md#lu-factorisation)
- [Cholesky-Banachiewicz](linear_algebra/cholesky.md#the-factorisation)
- [Classical and modified Gram-Schmidt, Householder QR](linear_algebra/qr.md)
- [Power, inverse and Rayleigh quotient iteration](linear_algebra/eigen-iterations.md#power-iteration-inverse-iteration-and-the-rayleigh-quotient)
- [Cyclic Jacobi eigenvalue method](linear_algebra/eigen-iterations.md#the-jacobi-method)
- [Unshifted and Wilkinson-shifted QR algorithm with deflation](linear_algebra/eigen-iterations.md#the-qr-algorithm)
- [SVD from the eigenproblem of AᵀA](linear_algebra/svd.md#the-decomposition)
- [Least squares by normal equations and by QR](linear_algebra/least-squares.md)
- [Linear algebra race benchmark](linear_algebra/index.md#the-reference-crate)

### FFTs

Fast Fourier transform engines and related spectral transforms.

Crate `lib_jsl_ffts`: [API reference](../api/lib_jsl_ffts/index.html) · [book chapter](fft/index.md) · 18 items

- [FFT (default engine: picks the algorithm by size)](fft/fft.md#the-production-engines)
- [Best FFT](fft/fft.md#the-production-engines)
- [Bluestein FFT](fft/bluestein-fractional.md#bluesteins-algorithm)
- [Fractional FFT](fft/bluestein-fractional.md#the-fractional-fourier-transform)
- [SIMD FFT (generic, x86, ARM, RISC-V)](fft/fft.md#the-production-engines)
- [FFT engine trait](fft/index.md#two-crates)
- [Real-input FFT](fft/real-multidimensional.md#the-real-fft-by-half-length-packing)
- [Multidimensional FFT (2D, 3D)](fft/real-multidimensional.md#multidimensional-transforms)
- [Discrete cosine and sine transforms](fft/dct.md)
- [Frequency grids and shifts (`fftfreq`, `rfftfreq`, `ifftshift`)](fft/real-multidimensional.md#helpers-frequencies-fast-lengths-and-n-d-transforms)
- [Fast transform lengths (`next_fast_len`)](fft/real-multidimensional.md#helpers-frequencies-fast-lengths-and-n-d-transforms)
- [N-dimensional real FFTs and DCTs/DSTs (`rfftn`, `dctn`, `dstn`)](fft/real-multidimensional.md#helpers-frequencies-fast-lengths-and-n-d-transforms)
- [FFTs of Hermitian signals (`hfft`, `ihfft`)](linear_algebra/qz-reordering.md#overview)
- [Fast Hankel transform (FFTLog: `fht`, `ifht`, `fhtoffset`)](linear_algebra/qz-reordering.md#fftlog)
- [Size-sweep benchmark](fft/index.md#two-crates)

### FFT reference

Readable reference FFT implementations for study, plus a benchmark comparing them with the production engines.

Crate `lib_jsl_ffts_reference`: [API reference](../api/lib_jsl_ffts_reference/index.html) · [book chapter](fft/index.md#two-crates) · 4 items

- [Simple Cooley-Tukey](fft/fft.md#the-radix-2-cooley-tukey-algorithm)
- [Optimised radix-2](fft/fft.md#twiddle-factors-and-accuracy)
- [Optimised split radix](fft/fft.md#split-radix)
- [FFT race benchmark](fft/index.md#two-crates)

## Probability, statistics and learning

Random numbers, statistical inference and machine learning.

### Random

Random number generators, quasi-random sequences, distributions and MCMC.

Crate `lib_jsl_random`: [API reference](../api/lib_jsl_random/index.html) · [book chapter](random/index.md) · 29 items

- [Histogram](random/generators.md#histograms)
- [Uniform RNG](random/generators.md#xoshiro256)
- [xoshiro256++](random/generators.md#xoshiro256)
- [SplitMix64](random/generators.md#seeding-with-splitmix64)
- Quasi-random sequences ([Sobol](random/quasi-random.md#the-sobol-sequence), [Halton](random/quasi-random.md#the-radical-inverse-and-the-halton-sequence))
- [Scrambled Sobol and Halton sequences (linear matrix scrambling, digit permutations)](random/quasi-random.md#scrambling)
- [Latin hypercube sampling](random/quasi-random.md#latin-hypercube-sampling)
- [Poisson-disk sampling (Bridson's algorithm)](statistics/mvn-cdf.md#poisson-disk-sampling)
- [Discrepancy (centered, wrap-around, mixture, L²-star) and scaling to a box](random/quasi-random.md#discrepancy)
- Markov chain Monte Carlo ([Metropolis-Hastings](random/mcmc.md#the-metropolis-hastings-algorithm))

#### Distributions

- [Exponential](random/distributions.md#inversion)
- [Uniform (float)](random/generators.md#xoshiro256)
- [Bernoulli](random/distributions.md#inversion)
- [Geometric](random/distributions.md#inversion)
- [Weibull](random/distributions.md#inversion)
- [Poisson](random/distributions.md#discrete-distributions-poisson-and-binomial)
- [Gaussian](random/distributions.md#the-normal-distribution-box-muller)
- [Chi-squared](random/distributions.md#the-normal-distribution-box-muller)
- [Student's t](random/distributions.md#the-normal-distribution-box-muller)
- [Gamma](random/distributions.md#rejection-the-gamma-distribution)
- [Beta](random/distributions.md#rejection-the-gamma-distribution)
- [Discrete distributions by the alias method and by guide-table inversion](random/variate-generation.md#the-alias-method)
- [Transformed density rejection (adaptive rejection sampling) for log-concave densities](random/variate-generation.md#transformed-density-rejection)
- [Ratio of uniforms](random/variate-generation.md#the-ratio-of-uniforms)
- [Numerical inversion of a distribution function by Hermite interpolation, with quasi-Monte Carlo variates](random/variate-generation.md#numerical-inversion-by-hermite-interpolation)
- [Simple ratio of uniforms for unimodal densities](random/variate-generation.md#the-simple-ratio-of-uniforms)
- [Numerical inversion from the density alone by polynomial interpolation (`NumericalInversePolynomial`, `FastGeneratorInversion`)](random/variate-generation.md#numerical-inversion-by-polynomial-interpolation)
- [Multivariate ratio of uniforms for unimodal densities in any dimension](random/variate-generation.md#the-multivariate-ratio-of-uniforms)
- [Log-normal](random/distributions.md#the-normal-distribution-box-muller)
- [Cauchy](random/distributions.md#inversion)
- [Binomial](random/distributions.md#discrete-distributions-poisson-and-binomial)
- [Multivariate normal](random/distributions.md#multivariate-normal)
- [Dirichlet](random/distributions.md#rejection-the-gamma-distribution)

### Statistics

Descriptive and circular statistics, correlation, robust regression, distances, hypothesis tests, density estimation and resampling.

Crate `lib_jsl_statistics`: [API reference](../api/lib_jsl_statistics/index.html) · [book chapter](statistics/index.md) · 37 items

- [Descriptive statistics](statistics/descriptive.md)
- [Distribution objects: pdf, cdf, sf, quantiles and moments for 20 continuous and 5 discrete distributions](statistics/distributions.md#four-views-of-one-distribution)
- [Maximum-likelihood fitting of distributions](statistics/distributions.md#maximum-likelihood)
- [Owen's T function and the skew-normal distribution; the von Mises distribution function](statistics/distributions.md#two-less-common-distribution-functions)
- Correlation and covariance ([Pearson](statistics/correlation.md#pearsons-correlation), [Spearman](statistics/correlation.md#spearmans-rank-correlation), [Kendall](statistics/correlation.md#kendalls-tau))
- Hypothesis tests ([t tests](statistics/hypothesis-tests.md#students-and-welchs-t-tests), [chi-square](statistics/hypothesis-tests.md#chi-square-tests-for-counts), [ANOVA](statistics/hypothesis-tests.md#one-way-analysis-of-variance), [Kolmogorov-Smirnov](statistics/hypothesis-tests.md#kolmogorov-smirnov-tests), [Mann-Whitney](statistics/hypothesis-tests.md#the-mann-whitney-u-test))
- [Kernel density estimation](statistics/kernel-density.md)
- Normality tests ([Shapiro-Wilk, Anderson-Darling, D'Agostino-Pearson, Jarque-Bera](statistics/more-tests.md#tests-of-normality))
- Equal variances ([Levene, Bartlett, Fligner-Killeen](statistics/more-tests.md#equal-variances))
- Rank tests ([Kruskal-Wallis, Friedman, Wilcoxon signed-rank](statistics/more-tests.md#rank-tests))
- Exact tests ([Fisher's exact test, binomial test](statistics/more-tests.md#exact-tests))
- [Permutation tests](statistics/more-tests.md#permutation-tests)
- Multiple comparisons ([Bonferroni, Holm, Benjamini-Hochberg, Benjamini-Yekutieli](statistics/more-tests.md#many-tests-at-once))
- Bootstrap ([percentile](statistics/bootstrap.md#percentile-intervals), [BCa](statistics/bootstrap.md#the-bca-interval))
- Straight-line fits ([least squares with standard errors](statistics/robust-regression.md#least-squares-and-its-standard-errors), [Theil-Sen and Siegel](statistics/robust-regression.md#robust-lines))
- [Trimmed means, z-scores and the mode](statistics/robust-regression.md#trimmed-means-z-scores-and-the-mode)
- [Circular statistics](statistics/robust-regression.md#circular-statistics)
- [Maximum-likelihood Box-Cox transform](statistics/robust-regression.md#the-box-cox-transform)
- [Distances between observations (13 metrics; `pdist`, `cdist`, `squareform`)](statistics/robust-regression.md#distances)
- [Rice distribution](statistics/multivariate-tests.md#the-rice-distribution)
- [Multivariate normal distribution](statistics/multivariate-tests.md#multivariate-distributions)
- [Multivariate Student t distribution](statistics/multivariate-tests.md#multivariate-distributions)
- [Dirichlet distribution](statistics/multivariate-tests.md#multivariate-distributions)
- [Wishart and inverse Wishart distributions](statistics/multivariate-tests.md#multivariate-distributions)
- [Multinomial distribution](statistics/multivariate-tests.md#multivariate-distributions)
- [Cramér-von Mises tests (one and two samples)](statistics/multivariate-tests.md#the-cramér-von-mises-tests)
- [Brunner-Munzel test](statistics/multivariate-tests.md#the-brunner-munzel-test)
- [Studentized range distribution](statistics/multivariate-tests.md#tukeys-honestly-significant-difference)
- [Tukey's HSD with simultaneous intervals (Tukey-Kramer, Games-Howell)](statistics/multivariate-tests.md#tukeys-honestly-significant-difference)
- [Odds ratio, conditional and sample, with exact and Woolf intervals](statistics/multivariate-tests.md#effect-sizes-for-contingency-tables)
- [Relative risk with Katz's interval](statistics/multivariate-tests.md#effect-sizes-for-contingency-tables)
- [Cramér's V, Tschuprow's T, Pearson's contingency coefficient](statistics/multivariate-tests.md#effect-sizes-for-contingency-tables)
- [Monte Carlo hypothesis tests](statistics/multivariate-tests.md#multivariate-distributions-and-further-tests)
- [Multivariate normal and t distribution functions (Genz's lattice method; exact bivariate normal)](statistics/mvn-cdf.md#genzs-transformation)
- [Multivariate normal with singular covariance](statistics/mvn-cdf.md#singular-covariances)
- [Dunnett's many-to-one comparisons, with simultaneous confidence intervals](statistics/mvn-cdf.md#dunnetts-test)
- [Quasi-Monte Carlo normal samples (`MultivariateNormalQMC`)](statistics/mvn-cdf.md#quasi-monte-carlo-normal-samples)

### Machine learning

Machine learning: regression, classification, clustering, dimensionality reduction, neural networks and boosting.

Crate `lib_jsl_machine_learning`: [API reference](../api/lib_jsl_machine_learning/index.html) · book chapters: [regression and classification](machine_learning/index.md), [clustering and dimensionality reduction](unsupervised/index.md), [neural networks, ensembles, model selection and sequence models](learning/index.md) · 40 items

#### Foundations

- [Model traits (regressor, classifier, clusterer, transformer)](machine_learning/foundations.md#the-model-traits)
- [Metrics](machine_learning/foundations.md#metrics)
- [Synthetic datasets](machine_learning/foundations.md#synthetic-data-sets)
- Preprocessing ([scaling](machine_learning/foundations.md#scaling), [train/test split](machine_learning/foundations.md#training-and-test-data))
- [Kernels](machine_learning/support-vector-machines.md#the-dual-problem-and-kernels)

#### Supervised

##### Regression

- [Least squares](machine_learning/linear-regression.md#least-squares)
- [General least squares](machine_learning/linear-regression.md#weighted-and-generalised-least-squares)
- [Ridge](machine_learning/linear-regression.md#ridge-regression)
- [Elastic net](machine_learning/linear-regression.md#the-lasso-and-the-elastic-net) ([coordinate descent](machine_learning/linear-regression.md#coordinate-descent))
- [Support vector regression](machine_learning/support-vector-machines.md#support-vector-regression)

##### Classification

- [k-nearest neighbours](machine_learning/nearest-neighbours.md)
- Phylogenetic trees ([UPGMA](unsupervised/hierarchical.md#upgma-and-the-molecular-clock), [neighbour joining](unsupervised/hierarchical.md#neighbour-joining))
- [Viterbi algorithm](learning/hidden-markov-models.md#the-viterbi-algorithm)
- [Decision trees](machine_learning/decision-trees.md#growing-a-tree-by-gini-impurity) and [random forests](machine_learning/decision-trees.md#bagging-and-random-features)
- [Support vector machine](machine_learning/support-vector-machines.md#the-maximal-margin-hyperplane) ([SMO](machine_learning/support-vector-machines.md#sequential-minimal-optimisation))
- [Logistic regression](machine_learning/logistic-regression.md)
- Naive Bayes ([Gaussian](machine_learning/naive-bayes.md#gaussian-naive-bayes), [multinomial](machine_learning/naive-bayes.md#multinomial-naive-bayes-for-counts))

#### Unsupervised

##### Clustering

- [k-means](unsupervised/k-means.md#lloyds-algorithm) ([k-means++](unsupervised/k-means.md#k-means-seeding-and-restarts))
- [k-medoids](unsupervised/k-means.md#k-medoids)
- [Hierarchical clustering](unsupervised/hierarchical.md#linkage-criteria)
- [Inconsistency coefficients and SciPy linkage matrices](unsupervised/hierarchical.md#inconsistency-and-leaf-order)
- [Optimal leaf ordering (Bar-Joseph-Gifford-Jaakkola)](unsupervised/hierarchical.md#inconsistency-and-leaf-order)
- [Whitening (`whiten`)](unsupervised/hierarchical.md#inconsistency-and-leaf-order)
- [DBSCAN](unsupervised/density.md#dbscan-core-border-and-noise-points)
- [HDBSCAN](unsupervised/density.md#hdbscan-every-density-at-once)
- [Gaussian mixture models](unsupervised/gaussian-mixtures.md#expectation-maximisation)
- [Spectral clustering](unsupervised/spectral.md#normalised-cuts-and-the-embedding)

##### Reduction

- [Principal component analysis](unsupervised/pca.md#directions-of-greatest-variance)
- [Kernel PCA](unsupervised/pca.md#kernel-pca)
- [t-SNE](unsupervised/embeddings.md#t-sne)
- [UMAP](unsupervised/embeddings.md#umap)
- [Linear discriminant analysis](unsupervised/lda.md#fishers-criterion)

#### Neural networks

- [Multilayer perceptron with backpropagation](learning/neural-networks.md#backpropagation)

#### Ensembles and model selection

- [Gradient boosting](learning/gradient-boosting.md#functional-gradient-descent)
- [Cross-validation](learning/model-selection.md#k-fold-cross-validation) and [grid search](learning/model-selection.md#grid-search)

#### Sequence models

- [HMM training (Baum-Welch)](learning/hidden-markov-models.md#baum-welch)

#### Demonstrations

- [Clustering](learning/index.md#demonstration-programs)
- [Regression](learning/index.md#demonstration-programs)
- [Classification](learning/index.md#demonstration-programs)
- [Embedding](learning/index.md#demonstration-programs)

## Signals, information and fields

Signal processing, information theory and coding, and electromagnetics.

### DSP

Digital signal processing routines including filters, transforms, resampling, and controls.

Crate `lib_jsl_dsp`: [API reference](../api/lib_jsl_dsp/index.html) · book chapters: [filter design, FIR and IIR filters, adaptive filters](filters/index.md), [spectral estimation, windows, resampling and multirate processing](spectral/index.md), [synchronisation, communications, radar and controls](comms/index.md), [image processing](image/index.md) · 146 items

#### Continuous

##### Filters

- [Bilinear transform](filters/iir-design.md#the-bilinear-transform)
- [Bilinear transform (zero-pole-gain form)](filters/iir-design.md#the-bilinear-transform)
- [Filter design types and band transforms (Zpk, Tf, lp2lp, lp2hp, lp2bp, lp2bs)](filters/analog-prototypes.md#frequency-transformations)
- [Bessel](filters/analog-prototypes.md#where-the-poles-are)
- [Butterworth](filters/analog-prototypes.md#where-the-poles-are)
- [Chebyshev type I and II](filters/analog-prototypes.md#where-the-poles-are)
- [Elliptic](filters/analog-prototypes.md#where-the-poles-are)

##### Spectral

- [freqs](filters/analog-prototypes.md#the-magnitude-squared-function)
- [Fourier integrals](spectral/chosen-frequencies.md#fourier-integrals)

#### Discrete

- [Stream operators](filters/convolution.md#implementation)
- [Sinc](filters/fir-design.md#the-window-method)
- [Cross-correlation](filters/convolution.md#cross-correlation-and-delay-estimation)
- [FFT cross-correlation](filters/convolution.md#cross-correlation-and-delay-estimation)
- [Convolution](filters/convolution.md#output-lengths-and-modes)
- [FFT convolution](filters/convolution.md#fast-convolution)

##### Windows

- [Boxcar](spectral/windows.md#families)
- [Triangular](spectral/windows.md#families)
- [Parzen](spectral/windows.md#families)
- [Bohman](spectral/windows.md#families)
- [Blackman](spectral/windows.md#families)
- [Nuttall](spectral/windows.md#families)
- [Blackman-Harris](spectral/windows.md#families)
- [Flat top](spectral/windows.md#families)
- [Bartlett](spectral/windows.md#families)
- [Bartlett-Hann](spectral/windows.md#families)
- [Hamming](spectral/windows.md#families)
- [Hann](spectral/windows.md#families)
- [Kaiser (including beta and tap-count estimation helpers)](spectral/windows.md#families)
- [Kaiser-Bessel derived](spectral/windows.md#families)
- [Gaussian](spectral/windows.md#families)
- [General Gaussian](spectral/windows.md#families)
- [Dolph-Chebyshev](spectral/windows.md#the-dolph-chebyshev-and-dpss-windows)
- [Cosine](spectral/windows.md#families)
- [Exponential](spectral/windows.md#families)
- [Tukey](spectral/windows.md#families)
- [Taylor](spectral/windows.md#families)
- [DPSS (Slepian)](spectral/windows.md#the-dolph-chebyshev-and-dpss-windows)
- [Lanczos](spectral/windows.md#families)
- [General cosine](spectral/windows.md#families)
- [General Hamming](spectral/windows.md#families)

##### Controls

- [Kalman filter](comms/controls.md#the-kalman-filter)
- [PID loop](comms/controls.md#pid-control)
- [State-space model](comms/controls.md#state-space-models)
- [Continuous-time state space: transfer-function conversions, exact simulation (lsim, step, impulse)](comms/continuous-time.md#exact-simulation)
- [Frequency response and Bode diagrams](comms/continuous-time.md#frequency-response)
- [Discretisation: zero- and first-order hold, impulse invariance, bilinear and Euler](comms/continuous-time.md#discretisation)
- [Pole placement by state feedback (Kautsky-Nichols-Van Dooren)](comms/continuous-time.md#pole-placement)
- [Zeros-poles-gain systems in continuous and discrete time (`ZerosPolesGain`)](comms/continuous-time.md#zeros-poles-and-gain-as-a-system)

##### Sources

- [Pulse train](comms/sources.md#waveforms-and-noise)
- [Ramp](comms/sources.md#waveforms-and-noise)
- [Triangle](comms/sources.md#waveforms-and-noise)
- [CORDIC (fixed point)](comms/sources.md#cordic)
- [Sinusoid and quadrature](comms/sources.md#phase-accumulation)
- [Square](comms/sources.md#waveforms-and-noise)
- [Noise](comms/sources.md#waveforms-and-noise)

##### Digital communications

- [Constellations](comms/modulation.md#constellations-and-gray-labelling)
- [Barker codes](comms/radar.md#barker-codes)
- [Decision feedback equaliser](comms/equalisation.md#the-decision-feedback-equaliser)
- [Farrow filter](comms/synchronisation.md#fractional-delay-the-farrow-filter)
- [Mueller timing detector](comms/synchronisation.md#timing-recovery)
- [OFDM](comms/modulation.md#ofdm)
- [FM](comms/modulation.md#frequency-modulation)
- [Pulse correlation tracker](comms/radar.md#finding-and-tracking-a-pulse)
- [Addressable shift register](comms/index.md#addressable-shift-register)
- [Ping-pong buffer](comms/index.md#ping-pong-buffer)

##### Image

###### Filters

- [Sobel](image/filtering.md#gradients-the-sobel-operator)
- [Gaussian blur](image/filtering.md#gaussian-blur)
- [Histogram equalisation](image/restoration.md#histogram-equalisation)
- [Sharpening](image/filtering.md#unsharp-masking)
- [Wiener filtering](image/restoration.md#the-adaptive-wiener-filter)
- [Rank filters: median, percentile, minimum, maximum](image/rank-geometric.md#rank-filters)
- [Gaussian derivative filters, Laplacian of Gaussian, laplace](image/rank-geometric.md#gaussian-derivatives)
- [Fourier-domain Gaussian, box and ellipse filters](image/fourier.md#the-transfer-functions)

###### Morphology

- [Binary erosion, dilation, opening, closing and hole filling](image/morphology.md#erosion-and-dilation)
- [Greyscale morphology, top-hats and morphological gradient](image/morphology.md#greyscale-morphology)
- [Distance transforms (exact Euclidean, chamfer)](image/morphology.md#distance-transforms)
- [Connected-component labelling and region measurements](image/morphology.md#labelling)

###### Geometric transforms

- [B-spline interpolation (orders 0–5) and map_coordinates](image/rank-geometric.md#interpolation-by-b-splines)
- [Affine transform, shift, zoom and rotate](image/rank-geometric.md#geometric-transforms)
- [Sub-pixel shift by a Fourier phase ramp](image/fourier.md#shifting-by-a-fraction-of-a-pixel)

###### Segmentation

- [Otsu's method](image/segmentation.md#otsus-threshold)
- [Canny edge detection](image/segmentation.md#canny-edges)
- [Watershed](image/segmentation.md#the-watershed)

###### Feature extraction

- [SIFT (scale-invariant feature transform)](image/features.md#sift)
- [SURF (speeded-up robust features)](image/features.md#surf-and-the-integral-image)
- [Hough transform](image/hough.md#lines-in-normal-form)
- [Blob detection](image/features.md#blobs-and-the-normalised-laplacian)

##### Filters

###### FIR

- [Boxcar integrator](filters/fir-design.md#differentiators-and-integrators)
- [Derivative filters](filters/fir-design.md#differentiators-and-integrators)
- [firwin](filters/fir-design.md#the-window-method)
- [firwin2](filters/fir-design.md#frequency-sampling)
- [Overlap-add FIR](filters/convolution.md#streams-overlap-add-and-overlap-save)
- [Remez exchange algorithm](filters/fir-design.md#parks-mcclellan-equiripple-design)
- [FFT FIR](filters/convolution.md#streams-overlap-add-and-overlap-save)

###### IIR

- [Bessel](filters/iir-design.md#the-design-recipe)
- [Biquad](filters/iir-structures.md#coefficient-sensitivity)
- [Butterworth](filters/iir-design.md#the-design-recipe)
- [Chebyshev type I](filters/iir-design.md#the-design-recipe)
- [Chebyshev type II](filters/iir-design.md#the-design-recipe)
- [Discrete linear filter (direct forms)](filters/iir-structures.md#direct-forms)
- [Elliptic](filters/iir-design.md#the-design-recipe)
- [Comb](filters/iir-structures.md#comb-filters)
- [Notch](filters/iir-structures.md#notch-and-peak-filters)
- [Peak](filters/iir-structures.md#notch-and-peak-filters)
- [Second-order sections (zpk2sos, tf2sos, sosfilt)](filters/sos-zero-phase.md#second-order-sections)
- [Steady-state initial conditions (lfilter_zi, sosfilt_zi)](filters/sos-zero-phase.md#starting-in-steady-state)
- [Zero-phase filtering (filtfilt, sosfiltfilt)](filters/sos-zero-phase.md#zero-phase)

##### Resampling

- [Polyphase arbitrary resampling](spectral/resampling.md#arbitrary-ratios)
- [Polyphase integer resampling](spectral/resampling.md#polyphase-resampling)

##### Spectral

- [Chirp-z transform](spectral/chosen-frequencies.md#the-chirp-z-transform)
- [freqz](filters/iir-design.md#evaluating-the-response)
- [Critically sampled polyphase filter bank](spectral/filter-banks.md#the-polyphase-analysis-bank)
- [Oversampled polyphase filter bank](spectral/filter-banks.md#critical-sampling-and-oversampling)
- [Non-uniformly sampled spectra](spectral/power-spectra.md#unevenly-sampled-data-lomb-scargle)
- [MUSIC](spectral/parametric.md#music)
- [Maximum entropy](spectral/parametric.md#burgs-method)
- [Linear predictive coding](spectral/parametric.md#linear-prediction-and-the-yule-walker-equations)
- [Wavelet transform](spectral/wavelets.md)
- [Welch power spectral density](spectral/power-spectra.md#variance-welch-averaging)
- [Short-time Fourier transform and spectrogram](spectral/power-spectra.md#the-short-time-fourier-transform-and-the-spectrogram)
- [Hilbert transform and analytic signal](spectral/hilbert.md)
- [Goertzel algorithm](spectral/chosen-frequencies.md#goertzels-recursion)
- [Peak finding (prominence, width)](spectral/peaks.md)
- [Group delay and minimum-phase conversion (homomorphic)](spectral/signal-tools.md#group-delay-and-minimum-phase)
- [Least-squares FIR design (firls)](spectral/signal-tools.md#least-squares-fir-design)
- [Decimation and FFT resampling](spectral/signal-tools.md#rate-changes)
- [Median filter and amplitude envelope](spectral/signal-tools.md#robust-smoothing-and-envelopes)
- [Partial fractions (residue, residuez) and their inverses](spectral/partial-fractions-waveforms.md#partial-fractions)
- [Deconvolution by polynomial division](spectral/partial-fractions-waveforms.md#deconvolution)
- [Zero-pole-gain conversions (tf2zpk, zpk2tf, ss2zpk, zpk2ss)](spectral/partial-fractions-waveforms.md#overview)
- [Zoom FFT](spectral/partial-fractions-waveforms.md#zoom-fft)
- [Test waveforms: chirps, polynomial sweeps, Gaussian pulses, sawtooth and square waves](spectral/partial-fractions-waveforms.md#waveforms-and-delays)
- [Padé approximation of time delays; default step-response time grids](spectral/partial-fractions-waveforms.md#waveforms-and-delays)
- [Cross spectral density and coherence](spectral/signal-tools.md#cross-spectra-and-coherence)

##### Transformations

- [Channel impairment](comms/equalisation.md#a-channel-in-software)
- [Channel receiver](comms/equalisation.md#a-channel-in-software)
- [Channel transmitter](comms/equalisation.md#a-channel-in-software)
- [Frequency mixer](comms/sources.md#frequency-mixing)
- [Non-linearity transformer](comms/equalisation.md#non-linearities)

##### Adaptive filters

- [LMS and normalised LMS](filters/adaptive.md#lms-stochastic-gradient-descent)
- [RLS](filters/adaptive.md#rls-exact-recursive-least-squares)

##### Synchronisation

- [Phase-locked loop](comms/synchronisation.md#the-loop)
- [Costas loop](comms/synchronisation.md#costas-loops)

##### Multirate and radar

- [CIC filters](spectral/resampling.md#cic-filters)
- [Half-band filters](spectral/resampling.md#half-band-filters)
- [Pulse compression (matched filtering, chirps)](comms/radar.md#chirps)

### Information

Information theory and coding: source coding, LFSRs, CRC and SHA-256, error-correcting codes.

Crate `lib_jsl_information`: [API reference](../api/lib_jsl_information/index.html) · book chapters: [information theory](information/index.md), [error-correcting codes](coding/index.md) · 19 items

#### Source coders

- [Source coder trait](information/entropy-coding.md#implementation)
- [Arithmetic](information/entropy-coding.md#arithmetic-coding)
- [Huffman](information/entropy-coding.md#huffman-coding)
- [LZ77](information/dictionary-coding.md#lz77-a-sliding-window)
- [LZ78](information/dictionary-coding.md#lz78-an-explicit-dictionary)
- [LZW](information/dictionary-coding.md#lzw-no-explicit-byte)
- [Shannon-Fano](information/entropy-coding.md#shannon-fano-coding)
- [Gray codes](information/entropy.md#gray-codes)

#### LFSRs

- [LFSR](information/lfsr.md#the-recurrence-and-its-polynomial)
- [Maximum length polynomials](information/lfsr.md#testing-primitivity)
- [Gold codes](information/lfsr.md#gold-codes)

#### Operators

- [SHA-256](information/checksums.md#sha-256)
- [CRC-32](information/checksums.md#crc-division-over-gf2)
- [Entropy](information/entropy.md#entropy)

#### Forward error correction

- [LDPC](coding/ldpc.md#belief-propagation)
- [Polar](coding/polar.md#the-polarising-transform)
- [Hamming](coding/hamming.md#the-parity-check-matrix)
- [Reed-Solomon](coding/reed-solomon.md#decoding)
- [Convolutional](coding/convolutional.md#maximum-likelihood-decoding-on-the-trellis)

### Electromagnetics

Electromagnetics: fields, antennas, arrays, beamforming, direction finding, transmission lines, propagation, MoM and FDTD.

Crate `lib_jsl_electromagnetics`: [API reference](../api/lib_jsl_electromagnetics/index.html) · book chapters: [fields, antennas, arrays and beamforming](em-arrays/index.md), [transmission lines, propagation and computational methods](em-waves/index.md) · 39 items


Design and conventions: `crates/electromagnetics/DESIGN.md`


#### Foundations

- [Conventions (units, configurable time convention, media)](em-arrays/fields.md#conventions)
- [Coordinate systems](em-arrays/fields.md#bases-interpolation-and-rigid-transforms)
- [Polarisation bases (linear, circular)](em-arrays/fields.md#bases-interpolation-and-rigid-transforms)
- [Rigid transforms (translation, rotation)](em-arrays/fields.md#bases-interpolation-and-rigid-transforms)

#### Fields

- [Domains and quadrature (surface, volume)](em-arrays/fields.md#domains-and-quadrature)
- [Field container (scalar/vector, harmonic/time-varying, quantities)](em-arrays/fields.md#overview)
- [Coordinate conversion](em-arrays/fields.md#bases-interpolation-and-rigid-transforms)
- [Interpolation (nearest, linear, cubic)](em-arrays/fields.md#bases-interpolation-and-rigid-transforms)
- [Vector calculus (volume)](em-arrays/fields.md#vector-calculus-on-curvilinear-grids)
- [Surface vector calculus (gradient, divergence, curl, Laplace-Beltrami)](em-arrays/fields.md#vector-calculus-on-curvilinear-grids)
- [Physics operations (Poynting, power, potentials)](em-arrays/fields.md#physics-on-fields)

#### Antenna models

- [Hertzian dipole](em-arrays/antennas.md#electric-and-magnetic-dipoles)
- [Magnetic loop](em-arrays/antennas.md#electric-and-magnetic-dipoles)
- [Half-wave and finite dipoles](em-arrays/antennas.md#thin-wire-dipoles)
- [Dish](em-arrays/antennas.md#apertures-the-dish)
- [Patch antenna](em-arrays/antennas.md#microstrip-patches)

#### Arrays and signal models

- [Sensor arrays and responses](em-arrays/beamforming.md#arrays-and-steering-vectors)
- [Point source scenes](em-arrays/beamforming.md#scenes-and-covariance)
- [Distributed source and noise temperature scenes](em-arrays/beamforming.md#scenes-and-covariance)
- [Covariance models](em-arrays/beamforming.md#scenes-and-covariance)

#### Algorithms

- [Overlap integral](em-arrays/fields.md#physics-on-fields)
- [CFM beamformer](em-arrays/beamforming.md#beamformers)
- [Max-SNR beamformer](em-arrays/beamforming.md#beamformers)
- [LCMV and MVDR beamformers](em-arrays/beamforming.md#beamformers)

#### Transmission lines and networks

- [Transmission lines (impedance transformation, standing waves)](em-waves/transmission-lines.md#lines)
- [S-parameters and network conversions](em-waves/transmission-lines.md#two-port-parameters)
- [Smith chart](em-waves/transmission-lines.md#the-smith-chart)

#### Propagation and systems

- [Friis transmission and path loss](em-waves/propagation.md#free-space-and-link-budgets)
- [Multipath and two-ray models](em-waves/propagation.md#the-two-ray-model)
- [Atmospheric attenuation](em-waves/propagation.md#the-atmosphere)
- [Radar equation](em-waves/propagation.md#the-radar-equation)

#### Advanced algorithms

- [Spherical wave expansion](em-waves/near-to-far.md#spherical-wave-expansions)
- [Near-field to far-field transformation](em-waves/near-to-far.md#spherical-near-field-to-far-field)
- [Direction-of-arrival estimation on sensor arrays](em-arrays/direction-finding.md#beam-scanning-spectra)
- [Method of moments (wire antennas)](em-waves/method-of-moments.md#halléns-equation)
- [FDTD solver](em-waves/fdtd.md#the-yee-scheme-in-one-dimension)

#### Demonstrations

- [Antenna patterns](em-arrays/antennas.md#in-practice)
- [Field containers](em-arrays/fields.md#in-practice)
- [Beamforming](em-arrays/beamforming.md#in-practice)

## Discrete mathematics and geometry

Number theory, graphs and computational geometry.

### Number theory

Number theory: modular arithmetic, primes, factorisation, the Chinese remainder theorem and polynomials.

Crate `lib_jsl_number_theory`: [API reference](../api/lib_jsl_number_theory/index.html) · book chapter: [number theory](number-theory/index.md) · 10 items

- [Base exponent in modulus](number-theory/modular-arithmetic.md#inverses-and-powers)
- [Greatest common divisor](number-theory/modular-arithmetic.md#euclids-algorithm-and-bézout-coefficients)
- [Integer square root](number-theory/modular-arithmetic.md#integer-square-roots)
- [Multiplicative inverse modulo](number-theory/modular-arithmetic.md#inverses-and-powers)
- [Polynomial](number-theory/polynomials.md#roots-from-the-companion-matrix)
- [Text coded integer](number-theory/polynomials.md#decimal-string-integers)
- [Prime sieves](number-theory/primes.md#sieves)
- [Primality testing (Miller-Rabin)](number-theory/primes.md#millerrabin)
- [Integer factorisation](number-theory/primes.md#pollards-rho)
- [Chinese remainder theorem](number-theory/modular-arithmetic.md#the-chinese-remainder-theorem)

### Graph

Graph representations and algorithms: shortest paths, spanning trees, flows and orderings.

Crate `lib_jsl_graph`: [API reference](../api/lib_jsl_graph/index.html) · book chapter: [graph algorithms](graph/index.md) · 11 items

- [Graph representation helpers (edge lists, adjacency)](graph/traversal.md#representation)
- [Shortest paths (Dijkstra, Bellman-Ford, A*)](graph/shortest-paths.md#dijkstra)
- [All-pairs shortest paths (Floyd-Warshall)](graph/shortest-paths.md#floydwarshall)
- [Minimum spanning trees (Kruskal, Prim)](graph/spanning-trees.md#kruskal)
- [Maximum flow (Edmonds-Karp, Dinic)](graph/max-flow.md#residual-networks-and-augmenting-paths)
- [Topological sort and strongly connected components](graph/traversal.md#topological-sorting)
- [All-pairs shortest paths (Johnson)](graph/matching-laplacian.md#johnsons-algorithm)
- [k shortest loopless paths (Yen)](graph/matching-laplacian.md#yens-k-shortest-paths)
- [Maximum bipartite matching (Hopcroft-Karp) and structural rank](graph/matching-laplacian.md#hopcroft-karp)
- [Minimum-weight full bipartite matching](graph/matching-laplacian.md#minimum-weight-matching-by-shortest-augmenting-paths)
- [Graph Laplacians](graph/matching-laplacian.md#the-laplacian)

### Geometry

Geometry: 1D to 4D types, Delaunay and Voronoi, convex hulls, spatial trees, intersections and mesh processing.

Crate `lib_jsl_geometry`: [API reference](../api/lib_jsl_geometry/index.html) · book chapter: [computational geometry](geometry/index.md) · 60 items

- [Common](geometry/types.md#keyed-tables-and-the-registry)
- [Concrete types](geometry/types.md#points-and-vectors)
- [Coordinate systems](geometry/types.md#coordinate-systems)
- [Geometric traits](geometry/types.md#traits-and-transformations)
- [Registry](geometry/types.md#keyed-tables-and-the-registry)
- [Tables](geometry/types.md#keyed-tables-and-the-registry)
- [Transformation traits](geometry/types.md#traits-and-transformations)
- [Transform support (2D and 3D helpers)](geometry/types.md#traits-and-transformations)

#### 0D

- [Points](geometry/types.md#points-and-vectors)

#### 1D

- [Coordinate vector 1D](geometry/types.md#points-and-vectors)
- [Line 1D](geometry/types.md#lines-planes-and-polygons)
- [Plane 1D](geometry/types.md#lines-planes-and-polygons)
- [Unit vector 1D](geometry/types.md#points-and-vectors)

#### 2D

- [Conversions](geometry/types.md#coordinate-systems)
- [Coordinate vector 2D](geometry/types.md#points-and-vectors)
- [Free vector 2D](geometry/types.md#points-and-vectors)
- [Line 2D](geometry/types.md#lines-planes-and-polygons)
- [Mesh 2D](geometry/types.md#meshes)
- [Plane 2D](geometry/types.md#lines-planes-and-polygons)
- [Polygon face 2D](geometry/types.md#lines-planes-and-polygons)
- [Triangle 2D](geometry/types.md#lines-planes-and-polygons)
- [Unit vector 2D](geometry/types.md#points-and-vectors)

#### 3D

- [Conversions](geometry/types.md#coordinate-systems)
- [Coordinate vector 3D](geometry/types.md#points-and-vectors)
- [Free vector 3D](geometry/types.md#points-and-vectors)
- [Line 3D](geometry/types.md#lines-planes-and-polygons)
- [Plane 3D](geometry/types.md#lines-planes-and-polygons)
- [Polygon face 3D](geometry/types.md#lines-planes-and-polygons)
- [Surface mesh 3D](geometry/types.md#meshes)
- [Tetrahedron 3D](geometry/types.md#lines-planes-and-polygons)
- [Triangle 3D](geometry/types.md#lines-planes-and-polygons)
- [Unit vector 3D](geometry/types.md#points-and-vectors)
- [Volume mesh 3D](geometry/types.md#meshes)

#### 4D

- [Space-time vector](geometry/spacetime.md#minkowski-space-and-lorentz-boosts)
- [Christoffel symbols](geometry/spacetime.md#christoffel-symbols-and-geodesics)

#### Algorithms

- [Delaunay triangulation](geometry/delaunay-voronoi.md#delaunay-triangulation)
- [Convex hull](geometry/hulls-booleans.md#the-monotone-chain)
- [Slicing](geometry/meshes.md#slicing)
- [Rotations](geometry/rotations.md#rotation-matrices-and-euler-angles)
- [Quaternions](geometry/rotations.md#quaternions)
- [Nearest point finding](geometry/intersections.md#closest-points)
- [Intersection](geometry/intersections.md#intersection-tests)
- [k-d trees](geometry/spatial-trees.md#k-d-trees)
- [Octrees](geometry/spatial-trees.md#quadtrees-and-octrees)
- [Quadtrees](geometry/spatial-trees.md#quadtrees-and-octrees)
- [Voronoi diagrams](geometry/delaunay-voronoi.md#voronoi-diagrams)
- [Convex hulls in any dimension (n-D Quickhull)](geometry/hulls-nd.md#quickhull)
- [Delaunay triangulations in any dimension, with point location and `add_points`](geometry/hulls-nd.md#delaunay-triangulations-by-lifting)
- [Furthest-site Delaunay triangulations](geometry/hulls-nd.md#delaunay-triangulations-by-lifting)
- [Voronoi diagrams in any dimension](geometry/hulls-nd.md#voronoi-diagrams-and-point-location)
- [Half-space intersection](geometry/hulls-nd.md#half-spaces-and-spheres)
- [Spherical Voronoi diagrams with region areas](geometry/hulls-nd.md#half-spaces-and-spheres)
- [Mesh smoothing and decimation](geometry/meshes.md#laplacian-and-taubin-smoothing)
- [Polygon boolean operations](geometry/hulls-booleans.md#the-greinerhormann-algorithm)
- [Rotation fitting (`align_vectors`, Kabsch/Wahba)](geometry/alignment.md#wahbas-problem-and-kabschs-algorithm)
- [Mean of rotations](geometry/alignment.md#the-mean-rotation)
- [Rotation vectors, modified Rodrigues parameters and uniform random rotations](geometry/alignment.md#representations-and-random-rotations)
- [Procrustes analysis](geometry/alignment.md#procrustes-analysis)
- [Geometric slerp on the n-sphere](geometry/alignment.md)
- [Hausdorff distance](geometry/alignment.md#the-hausdorff-distance)
- [k-d tree pair search, pair counts and periodic boxes](geometry/alignment.md#periodic-boxes)

## Foundations and input/output

Shared types, utilities, sorting and file formats.

### Core

Shared foundation types, aliases, and traits for the lib_jsl workspace.

Crate `lib_jsl_core`: [API reference](../api/lib_jsl_core/index.html) · book chapter: [foundations](foundations/index.md) · 3 items

- [Data types and traits](foundations/core-utils.md#errors-and-numeric-traits)
- [Constants](foundations/core-utils.md#constants)
- [CODATA 2022 constants by name, with units and uncertainties](foundations/core-utils.md#codata-constants-by-name)

### Utils

Terminal plots, unit conversion and numerical helpers.

Crate `lib_jsl_utils`: [API reference](../api/lib_jsl_utils/index.html) · book chapter: [foundations](foundations/index.md) · 3 items

- [Terminal plots (Cartesian and polar)](foundations/core-utils.md#terminal-plots)
- [Unit conversion](foundations/core-utils.md#unit-conversion)
- [Machine epsilon](foundations/core-utils.md#machine-epsilon-and-ulps)

### Sorting and selection

Sorting and selection algorithms.

Crate `lib_jsl_sorting`: [API reference](../api/lib_jsl_sorting/index.html) · book chapter: [sorting and selection](sorting/index.md) · 5 items

- [Quicksort](sorting/comparison-sorts.md#quicksort)
- [Heapsort](sorting/comparison-sorts.md#heapsort)
- [Select M largest](sorting/selection.md#selecting-the-m-largest)
- [Equivalence classes](sorting/selection.md#equivalence-classes)
- [Shell's method](sorting/comparison-sorts.md#shells-method)

### File IO

Readers and writers for WAV, JPEG, PNG, Netpbm, CSV, NumPy .npy and .npz, Matrix Market, MATLAB (levels 4, 5 and 7.3), IDL save files, HDF5 and NetCDF-4, Harwell-Boeing, NetCDF-3, Fortran unformatted and ARFF files.

Crate `lib_jsl_file_io`: [API reference](../api/lib_jsl_file_io/index.html) · book chapter: [foundations](foundations/index.md) · 18 items

#### Audio

- [WAV files](foundations/audio.md#wav-files)

#### Image

- [JPEG](foundations/images.md#baseline-jpeg)
- [JPEG files](foundations/images.md#baseline-jpeg)
- [Lossless images (PNG, PPM)](foundations/images.md#png-and-deflate)

#### Data

- [CSV files](foundations/data-files.md#csv)
- [NumPy .npy files](foundations/data-files.md#numpy-npy)
- [NumPy .npz archives: a ZIP reader and writer with ZIP64, stored and deflated members](foundations/data-files.md#numpy-npz)
- [Matrix Market files](foundations/scientific-files.md#matrix-market)
- [MATLAB level-5 MAT-files](foundations/scientific-files.md#matlab-level-5-files)
- [MATLAB level-4 MAT-files and version detection](foundations/scientific-files.md#matlab-level-4-files)
- [IDL save files (`readsav`), compressed or not, with pointers and structures](foundations/scientific-files.md#idl-save-files)
- [HDF5 files: groups, datasets, attributes, chunked and compressed data (read-only)](foundations/scientific-files.md#hdf5-matlab-v73-and-netcdf-4)
- [MATLAB v7.3 MAT-files](foundations/scientific-files.md#hdf5-matlab-v73-and-netcdf-4)
- [NetCDF-4 files](foundations/scientific-files.md#hdf5-matlab-v73-and-netcdf-4)
- [Harwell-Boeing files](foundations/scientific-files.md#harwell-boeing)
- [NetCDF-3 files](foundations/scientific-files.md#netcdf-3)
- [Fortran unformatted sequential files](foundations/scientific-files.md#fortran-records-and-arff)
- [ARFF files](foundations/scientific-files.md#fortran-records-and-arff)

## What the library does not cover

- Multigrid preconditioners, and complex sparse eigenvalue solvers and preconditioners
- Calling external BLAS or LAPACK, and distributed computing; parallelism is limited to the optional multithreaded matrix multiply (the `threading` feature)
- Hand-written SIMD intrinsics, except in the FFT engines
- Single precision and generic floating-point types: numerical routines compute in `f64` and `Complex<f64>` (`f32` appears only in data containers and file formats)
- General-purpose containers; data structures appear only where an algorithm needs them (k-d trees, union-find, graph representations, geometry tables)
- Complex number primitives (provided by `num-complex`)
- Arbitrary-precision arithmetic

</div>
