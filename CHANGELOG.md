# Changelog

All crates in the workspace share one version. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[semantic versioning](https://semver.org).

## [Unreleased]

### Changed

- Documentation: the README lists and links the crates.io listings, gives the release procedure and a current
  roadmap (issues #32–#38); the book's introduction has a "Getting the library" section; stale figures and
  references to closed issues are corrected.

## [Unreleased]

### Tried, not kept

- Nested dissection with several coarsenings per bisection (smallest separator wins): no change in fill or
  arithmetic on 100 × 100 and 200 × 200 grids (2.68e7 → 2.70e7, 2.58e8 → 2.55e8 operations). Reverted; recorded in the book.

## [2.49.0] - 2026-11-30

### Added

- `ConvexHullNd::facet_groups`: the facets of the polytope, each as the indices of the simplices that triangulate it. Coplanar pieces (a cube's face, a lattice's cell) are merged, and each group is triangulated by pulling from the facet's boundary, so the simplices depend only on the points (not on their order, nor on `add_points`), none is flat, and the neighbours across every ridge are consistent. The number of facets equals SciPy's number of distinct hyperplanes on lattices, cube surfaces, edges and cubes in 3 to 6 dimensions, and the number of simplices equals SciPy's in 3-D and for general position.

### Fixed

- `DelaunayNd` of cospherical cells in four or more dimensions had flat (zero-volume) simplices: the 4-cube had 34 simplices of which 13 were flat, the 5-cube 207 and 108. The cell's boundary is now taken from the hull of its vertices instead of from the joggled lifted facets, and joggle artefacts that are flat and isolated are dropped: the d-cubes give d! simplices of equal volume (6, 24, 120).
- Quickhull in six or more dimensions could panic (an unmatched neighbour) on nearly coplanar facets, for instance in the Delaunay triangulation of the 5-cube with its points in reverse order: when the horizon of the visible facets does not close up, facets a little below the visibility threshold are now taken as visible, in growing steps, until it does.

### Not done

- Matching Qhull's `Qt` triangulation of merged facets and its tie resolution in the Delaunay triangulation. Qhull's output contains zero-volume simplices (the 4-cube's cubic cells come out as 9, 9, 8, 8, 6, 6, 6, 6 tetrahedra with 3, 3, 2, 2, 0, 0, 0, 0 flat ones) and depends on the order in which it numbers its vertices (the diagonals of a grid alternate with a pattern that changes with the grid's size), which is not reproducible without its source. The book records the evidence.

## [2.48.0] - 2026-11-30

### Added

- `optimization::slsqp::slsqp`: SLSQP, SciPy's default method for constrained problems and `shgo`'s local solver: a BFGS-approximated quadratic program with the bounds and the linearised constraints at each step, Powell's damping, the ℓ₁ merit function with multiplier-following weights and a safeguarded line search, a relaxation of subproblems whose linearised constraints are inconsistent, and SciPy's tolerances (`ftol`, `maxiter`). Compared with SciPy 1.17 on Rosenbrock (34 iterations and 47 evaluations in both), HS071 (5 and 5), the box of surface area 6 (11 and 11), Rosenbrock with bounds (25 and 25), the tutorial problem (2 and 2, the same stationary point), and a case with inconsistent linearisations (6 and 10 iterations in both); in the disc 24 against 27 and on the tutorial from (−½, 1) 5 against 6. `SlsqpOptions`, `SlsqpResult` (with the multipliers, `nfev`, `njev`, `nit` and a status) and the book's table of constrained solvers has SLSQP rows.

### Changed

- `shgo` solves its local problems with `slsqp` (the box as its bounds) instead of `sqp` with the box as inequalities, as SciPy does.

## [2.47.0] - 2026-11-30

### Added

- HDF5 reader: **extensible-array chunk indexes** (the index of datasets that can grow along one dimension, as h5py writes with `maxshape=(None, …)` and `libver='latest'`): header, index block, super blocks and data blocks, with paged data blocks, filtered chunks, and the unlimited dimension first or last. Checked on a file with 131 500 one-element chunks (the later data blocks are paged) as well as small files.
- HDF5 reader: **layout version 5** (HDF5 2.0, for chunks over 4 GiB; it is version 4 with wider dimension sizes).
- HDF5 reader: the **LZF** filter (h5py's `compression='lzf'`), **array datatypes** (compound members and elements that are arrays), **datatypes committed to the file** (shared messages that point to another object's header), and **fill values**: chunks and datasets that were never written now read as the fill value instead of zero.
- The HDF5 reader names what it cannot read: virtual datasets, datasets in external files (which used to read as zeros), the shared message heap, and the SZIP, N-bit and scale-offset filters. Datasets over 4 GiB are refused as too large to read into memory (they used to be allocated).

### Changed

- The book's list of HDF5 limits is updated, and the test data has a script (`make_extensible.py`) that writes the new files.

## [2.46.0] - 2026-11-30

### Added

- `cobyqa_with`: COBYQA with linear constraints (`LinearConstraints`, kept exact instead of modelled: they enter the linearisations, the merit function, the multiplier estimates and the penalty bound) and a callback that sees the best point after every evaluation and stops the run (`CobyqaStatus::CallbackStop`). Against SciPy: x + y ≤ 1 on Rosenbrock 89 evaluations against 88, x + y = 1 33 against 33 (the same point), the callback stopping at the 20th evaluation in the same point and value.
- `CobyqaOptions`: `scale` (SciPy's mapping of the variables to the unit box, with the linear constraints transformed), `filter_size`, `store_history` and `history_size` (the objective and violation at every evaluation, in `CobyqaResult::fun_history` and `maxcv_history`), builder methods, and `constants: CobyqaConstants` with SciPy's 19 constants and the `improve_tcg` flag, validated as SciPy validates them.

### Changed

- Tried and not kept in `cobyla`: PRIMA's schedule for lowering ρ (a factor of ten, then geometric means). It cut evaluations (85 to 47 on the first example) but stopped short of the optimum at ρend = 10⁻⁴ on the Rosenbrock problem. The count against SciPy's and the stopping point on the first problem therefore stay as they were; both depend on PRIMA's subproblem solver, which is not available as source here.

## [2.45.0] - 2026-11-30

### Added

- `optimization::cobyqa::cobyqa`: COBYQA, SciPy's newer derivative-free method for bounds and nonlinear equality and inequality constraints. Quadratic models of the objective and every constraint interpolate `2n + 1` points (up to `(n + 1)(n + 2)/2` with `npt`), updated by minimum-Frobenius-norm steps; each iteration takes a Byrd–Omojokun step (normal step for the linearised constraints, tangential step for the Lagrangian model, second-order correction), judged on an ℓ₂ merit function with an adaptive penalty and multiplier estimates, with geometry steps that keep the interpolation set well posed. Options `CobyqaOptions` (`rhobeg`, `rhoend`, `max_evaluations`, `max_iterations`, `npt`, `feasibility_tol`, `target`) and a `CobyqaResult` with the exit status. Variables with equal bounds are removed. Compared with SciPy 1.17 on the tutorial, Rosenbrock-in-a-disc and HS071 problems (same optimum to 1e-8; 37/100/58 evaluations against SciPy's 37/110/53), on unconstrained Rosenbrock (150 against 144) and on a bounded sphere (29 against 29).

### Changed

- The book's constrained-optimisation table compares COBYQA with SciPy's.

## [2.44.0] - 2026-11-30

### Changed

- `bisplrep` places knots by FITPACK's `fpsurf` rule, as SciPy does: one knot at a time, in the direction whose largest interval sum of squared residuals is the larger (x on a tie), at the residual-weighted mean coordinate of the points in that interval; and the penalty weight starts from FITPACK's first value (the number of coefficients over the sum of the diagonal of R). The knots now equal SciPy's to 1e-12, and the smoothed surface on the book's 400-point example differs from SciPy's by 9e-7 (was 8e-2, with 11 × 10 knots against 11 × 11).
- The default `nxest`, `nyest` is `max(k + √(m/2), 2k + 3)` as in SciPy (the library added 1).

### Added

- A test against SciPy for the knots, the residual sum and the surface, including a target that the knot limit cannot reach (SciPy's `ier = 1`).

## [2.43.0] - 2026-11-30

### Added

- `shgo` simplicial sampling, SciPy's default: `ShgoSampling::{Simplicial, Sobol}` in `ShgoOptions` (`ShgoOptions::simplicial(iters)`; `with_samples` keeps Sobol sampling). The corners and centre of the box are triangulated and refined by edge midpoints; vertices violating an inequality stay in the complex with value +∞. Himmelblau's four minima are resolved by the fourth iteration.

### Changed

- `cobyla` follows Powell's rules for the simplex and the penalty, with a trust-region radius separate from ρ (as in the reimplementation SciPy ships from 1.16): the vertex replaced is the one with the largest barycentric weight of the new point, geometry is acceptable up to 2.1Δ and Δ/4, μ is lowered with ρ, and Δ grows after good steps. The constrained Rosenbrock problem took 4905 evaluations and now takes 1367 (SciPy: 1304 in the book's reference). From (1, 1) the first test problem now stops on the line x₁ = 0 (where every point satisfies the optimality conditions, as in SciPy) instead of at the minimum.
- `ShgoOptions` has a `sampling` field, and the default is simplicial.

## [2.42.0] - 2026-11-30

### Changed

- `ConvexHullNd` handles degenerate input as Qhull's facet merging does: a point on an edge or in the relative interior of a
  face is no longer a vertex (a vertex must be extreme: the normals of the facets meeting there must span the space), and
  the hull is rebuilt on the extreme points when some were not. Lattices, a cube's surface and edges, and 2-D/3-D/4-D
  point sets on faces now give SciPy's vertex counts, volumes and areas; this also holds after `add_points`.
- The default tolerance for "on a facet" is `10·d·ε·max(extent)` (was `100·d·ε·…`), so two nearly parallel planes
  1e-13 apart keep their vertices (SciPy 21, here 22 of 40 points; the old tolerance gave 19).
- Facets stay simplices (`Qt`), so in four or more dimensions the number of simplices of a merged facet can differ from Qhull's
  (a 5-cube: 228 here, 316 in SciPy); in 3-D it is fixed by the vertices and agrees.

### Added

- Tests against SciPy on 13 degenerate and nearly coplanar sets (`crates/geometry/tests/qhull_degenerate.rs`).

## [2.41.0] - 2026-11-29

### Added

- `random::sampling::MultivariateRatioUniforms`: the multivariate ratio of uniforms for a unimodal density in any
  dimension, with the box found by a derivative-free search or given (3-D correlated normal: mean, covariance and
  marginals checked; acceptance 27 % at d = 3).
- `pbwa` beyond SciPy's `|a|, |x| ≤ 5`: Taylor steps for the oscillatory and growing solutions (Wronskian 1e-14 up to
  |x| = 50), and the integral representation of the complex parabolic cylinder function for the decaying solution
  of the barrier region (a > 0, x > 0), where an integration from 0 loses e^{2S}; checked against mpmath.

### Changed

- `DelaunayNd` ties: cospherical facets are merged into cells and triangulated by pulling from the lexicographically
  smallest vertex, so the triangulation of a degenerate set (grids, cubes) depends only on the points, not on their order
  or on the joggle, and `add_points` equals a fresh triangulation there too. It is not Qhull's choice, which cannot be
  reproduced without emulating its internal numbering (SciPy gives a checkerboard of diagonals on an ordered grid).

## [2.40.0] - 2026-11-29

### Added

- `VoronoiNd::new_furthest_site` (SciPy's `Voronoi(furthest_site=True)`; ridges, vertices and regions identical to
  SciPy's on a random test set; only hull vertices have regions, all unbounded).
- `QhullOptions` (parsed from a Qhull option string: `QJ[n]` joggle, `E<n>` tolerance, and the options that are
  always on here) with `ConvexHullNd::with_options`, `DelaunayNd::with_options`,
  `DelaunayNd::new_furthest_site_with_options` and `VoronoiNd::with_options`. Unsupported options are errors.
  With a joggle a flat point set gives a sliver hull instead of an error, as in Qhull.
- Mathieu functions: a scaled evaluation of the Bessel product series (signs and logarithms) takes over where the
  direct one overflows; the modified functions now work beyond q = 2·10⁴ (Wronskian 2/π to 1e-7 at q = 10⁵).

### Changed

- `ConvexHullNd::add_points` and `DelaunayNd::add_points` (also furthest-site) grow the structure incrementally
  (Quickhull's step for the new points outside it; the Delaunay one lifts the new points in the frame fixed at
  construction) instead of recomputing. In general position the triangulation is a fresh one's; adding 50 points
  to 4000 in the plane takes 19 ms against 106 ms.

## [2.39.0] - 2026-11-29

### Added

- `random::numpy::{Pcg64, SeedSequence}`: NumPy's `default_rng(seed)` stream, bit for bit (checked against NumPy).

### Changed

- Multivariate normal and t distribution functions draw their lattice shifts as SciPy does (one row of `n`
  numbers per batch, column 0 unused for the normal), so with `Pcg64` a single estimate equals SciPy's to
  rounding. The full `cdf` may still differ from SciPy's in the sixth digit, where SciPy's lattice vector
  depends on how its FFT breaks a rounding-level tie.

- `SparseLu::refactor`: numerical refactoring of a matrix with the same pattern (pivot sequence and factor
  structure kept; refused when a pivot is poor). `solve_ivp_sparse` uses it for its Newton matrices: 8–15 % less
  time on the stiff reaction-diffusion chain (n = 200 and 1000), identical results.

### Measured, not changed

- `pro_rad2`/`obl_rad2`: 0.5 ms at low order, 8 ms at n = 20, 64 ms at n = 60 (c = 1). The cost grows with
  |λ|/c as documented, but is small enough that no second algorithm was added.

## [2.38.0] - 2026-11-29

### Added

- `QapMethod::FaqWith(FaqOptions)`: seeds and iteration limits through `quadratic_assignment`.
- `ConstrainedProblem::lagrangian_hessian_vector` (SciPy's `hessp`) for `HessianUpdate::Exact`, and a `Display`
  for `TrustConstrState` that prints SciPy's `verbose=2` line (a callback that prints it is the verbosity option).
- `IncompleteCholesky::ordered` with `IcOrdering` (natural, reverse Cuthill-McKee, minimum degree).
- `statistics::distributions::fast_generator_inversion(&dist)`: a `FastGeneratorInversion` from a distribution object.

## [2.37.0] - unreleased

### Added

- HDF5: dense link and attribute storage (fractal heap and version 2 B-tree), so groups with more than
  eight members and NetCDF-4 files with many variables read; chunk indexes of layout version 4 (single
  chunk, implicit, fixed array with pages, version 2 B-tree). Checked on files from h5py (`libver` v110
  and latest) and netCDF4, including B-trees with internal nodes (1500 links, 400 attributes).
- MATLAB v7.3: a structure's fields in MATLAB's order (`MATLAB_fields`).
- NetCDF-4: unlimited dimensions (`None`, with `numrecs`) and variables of subgroups (`group/name`).
- `H5Dataset::max_shape`; `mat4_encode_big_endian` (read by SciPy).
- Validated on real files: two MATLAB-written v7.3 MAT-files from the matio project (19 variables with
  nested structures, structure arrays, cells and sparse matrices; they are in the tests), and, not committed
  for their size, NOAA's ERSSTv5 NetCDF-4 file (10 million deflate-compressed, chunked values) and three
  real NetCDF-3 files from xarray-data: every variable's sum equals netCDF4's. The real MATLAB files
  showed that `MATLAB_fields` holds one-byte strings, not character codes, which the reader now handles.

### Changed

- The Hessenberg panel's matrix-vector product runs four rows at a time (bit-identical results), about 10 % off
  the reduction at n = 1024. A sweep of the multi-bulge constants (bulges 4 to 16, chunk 16 to 48) showed no
  difference beyond the run-to-run noise: the eigenproblem stays at about 1.9× LAPACK at n = 1024, with the
  time split between the Hessenberg reduction (0.45 s, memory-bound), the sweeps' matrix products (0.7 s)
  and early deflation (0.35 s).

### Not done

- HDF5 extensible-array chunk indexes and layout version 5 (new in HDF5 2.0), writing HDF5, `.npz`
  streaming (#45).

## [2.36.0] - unreleased

### Added

- `IncompleteCholesky::ic_k(a, level, modified)`: IC(k) by levels of fill and modified incomplete
  Cholesky (MIC) with diagonal compensation, by a right-looking elimination. On the 2-D Laplacian
  CG takes 41 and 51 iterations with MIC(0) against 67 and 90 with IC(0) (60² and 100² grids);
  IC(2) matches ICT(1e-2, 15) at the same fill.
- `obl_rad1` at ξ = 0 returns the limit (value and derivative) instead of NaN.

### Not done

- n-D Quickhull facet merging and `qhull_options`, the furthest-site Voronoi diagram, multiple
  elimination for `minimum_degree`, separator refinement for `nested_dissection`, scaled Mathieu
  evaluation beyond q = 2·10⁴, and seeded `MultivariateNormal::cdf` remain open (#44).

## [2.35.0] - unreleased

### Added

- `trust_constr_with`: a choice of Hessian (`HessianUpdate::Bfgs`, `Sr1`, `Exact`, the last through the new
  `ConstrainedProblem::lagrangian_hessian`) and a per-iteration callback that can stop the solve.
- `FaqOptions::shuffle_input` for `quadratic_assignment_seeded`.

### Changed

- LSODA switches from Adams to BDF when the BDF step is at least 3 (was 5) times the stability-limited Adams
  step. On the 200-unknown reaction-diffusion chain it now takes SciPy's 78 steps (was 776) and agrees with
  SciPy's final state to 9e-9 (was 1e-7); the test suite and the other tables are unchanged.
- `solve_ivp_sparse`: the minimum-degree ordering of the Newton matrices is computed once per sparsity pattern
  instead of at every factorisation.

### Not done

- COBYQA, Powell's exact `cobyla` update rules, `shgo` simplicial sampling and SLSQP local solves, and
  `bisplrep`'s exact knot placement remain open (#43).

## [2.34.0] - unreleased

### Added

- `random::sampling`: `SimpleRatioUniforms` (bounds found numerically from the mode),
  `NumericalInversePolynomial` (inversion from the density alone: adaptive Gauss-Legendre masses,
  Chebyshev-Lobatto polynomial pieces of order 1–17; `ppf`, `cdf`, `rvs`, `qrvs_sobol`, `u_error`,
  `area`) and `FastGeneratorInversion` (order 5, resolution 1e-12, with a location and a scale).
  Against SciPy's `NumericalInversePolynomial` at order 5: u-error 5e-13 against 9e-13, with about
  50 % more intervals. Checked by Kolmogorov-Smirnov tests. SciPy's `FastGeneratorInversion` takes a
  distribution object; here the density is given.

## [2.33.0] - unreleased

### Changed

- Matrix inverse, performance: the triangular solves inside the LU inverse are recursive on halves of
  the rows, so the updates are large matrix products and only triangles of order 16 are solved row
  by row (before: blocks of 32). Time relative to LAPACK (OpenBLAS, one thread): n = 64 from 1.8× to
  1.0×, n = 256 1.0×, n = 1024 from 1.7× to 1.2×. LU itself is unchanged (1.1–1.5× at n = 64 to 1024,
  within the 20 % run-to-run variation of the machine); a leaf-size experiment gave no gain.

## [2.32.0] - unreleased

### Changed

- General (non-symmetric) eigenproblem, performance: a blocked Hessenberg reduction, multi-bulge QR
  sweeps whose updates are applied by matrix products (the idea of LAPACK's `laqr5`), the aggressive
  early deflation window applied by matrix products, and real-arithmetic eigenvectors for real
  matrices (no complex Schur form). With eigenvectors, time relative to LAPACK (OpenBLAS, one
  thread): 3.3× to about 1.9× at n = 1024, 2.1× to about 1.2× at n = 512. Results agree with
  the previous code to rounding; new tests check the blocked reduction, the pipelined sweeps and
  the eigenvector residuals. The remaining gap is listed in #38.

## [2.31.0] - 2026-11-29

### Added

- `file_io::hdf5`: a read-only HDF5 reader (`hdf5_decode`, `read_hdf5_file`, `Hdf5File`, `H5Array`,
  `H5Value`, `H5Type`): superblock versions 0–3 with a user block, object headers of versions 1 and 2,
  symbol-table and link-message groups, compact, contiguous and chunked datasets with deflate,
  shuffle and Fletcher-32, integers, floats, strings (fixed and variable length), enumerations,
  compounds, references and variable-length sequences, and attributes. Dense link and attribute
  storage and the newest chunk indexes are refused with an error naming the feature.
- `mat73_decode` / `read_mat73_file`, and `mat_decode_any` now reads MATLAB v7.3 MAT-files into the
  same `MatValue`s as levels 4 and 5 (numeric, complex, logical, char, empty, sparse, cell, struct).
- `netcdf4_decode` / `read_netcdf4_file`: NetCDF-4 files as the classic `NetCdf` model.
- Checked against files written by h5py and netCDF4 (13 of 13 datasets identical to h5py's sums).
  No file written by MATLAB itself was available, so the v7.3 mapping was tested on files given
  MATLAB's layout (attributes, transposed storage, `#refs#`) with h5py.

## [2.30.0] - 2026-11-29

### Added

- `random::sampling`: random variate generation from a given density, mass or distribution
  function, after UNU.RAN's methods: `DiscreteAliasUrn` and `DiscreteGuideTable`,
  `TransformedDensityRejection` (adaptive hat, log-concavity checked at the construction points),
  `rvs_ratio_uniforms`, and `NumericalInverseHermite` (`ppf`, `rvs`, `u_error`) at SciPy's
  resolution of 1e-12 (u-error 5e-13 against SciPy's 9e-13, with 17–33 % more intervals). Both
  inversion generators have `qrvs_sobol` for quasi-Monte Carlo variates. Checked by
  Kolmogorov-Smirnov and chi-square tests, and against SciPy's quantile errors.
- Not included: `NumericalInversePolynomial`, `SimpleRatioUniforms`, `FastGeneratorInversion`.

## [2.29.0] - 2026-11-29

### Added

- `linalg::sparse`: complex sparse matrices. `ComplexCooMatrix` and `ComplexCsrMatrix` (products,
  adjoint, transpose, conjugate, sums, diagonal, conversions from dense and from real and imaginary
  parts); `ComplexSparseLu` (left-looking LU with partial pivoting by modulus, with the real
  orderings or any column order) and `spsolve_complex`; and `cg_complex` (Hermitian positive
  definite), `gmres_complex` and `bicgstab_complex` for any `ComplexLinearOperator`, with the
  `ComplexJacobi` preconditioner. The solve agrees with SciPy's to 4e-16 and the iterative solvers
  take exactly SciPy's numbers of iterations.

## [2.28.0] - 2026-11-29

### Added

- `geometry::hull_nd`: `DelaunayNd::new_furthest_site` (SciPy's `Delaunay(furthest_site=True)`:
  simplices whose circumsphere contains all the points, from the upper facets of the lifted hull;
  identical to SciPy's on random 2-D and 3-D sets), and `add_points` on `ConvexHullNd` and
  `DelaunayNd` (recomputes from all the points).
- `optimization::qap`: `quadratic_assignment_seeded` with `FaqOptions` (seeds `partial_match`,
  iteration limit, tolerance) and an optional randomised start from any uniform source; the
  barycentre-start results, with seeds, are identical to SciPy's, iteration counts included.

### Not done

- COBYQA, SciPy's `cobyla` update rules, `trust_constr` Hessian options and callbacks, simplicial
  sampling for `shgo`, LSODA's stiffness switching as in ODEPACK, mass matrices and symbolic LU reuse
  in `solve_ivp`, FITPACK's exact knot placement in `bisplrep`, and Quickhull facet merging stay
  listed in #42 and #38.

## [2.27.0] - 2026-11-29

### Added

- `statistics::mvn_cdf::dunnett_confidence_interval`: Dunnett's simultaneous confidence
  intervals for the treatment-minus-control differences, two-sided or one-sided (SciPy's
  `DunnettResult.confidence_interval`). The critical value is found by bisection on the
  multivariate t probability with one fixed stream of lattice shifts, so the root finding is not
  disturbed by the quasi-Monte Carlo noise. It agrees with SciPy's to within SciPy's own run-to-run
  difference (1e-3).

- `special_functions::spheroidal::{pro_rad2, obl_rad2}`: the spheroidal radial functions of the
  second kind and their derivatives, from the large-`ξ` series of the outgoing solution
  `R⁽¹⁾ + iR⁽²⁾` (a five-term recurrence derived from the radial equation) integrated inward.
  They satisfy the Wronskian `R⁽¹⁾R⁽²⁾′ − R⁽¹⁾′R⁽²⁾ = 1/(c(ξ² ∓ 1))` to 1e-10 or better. SciPy's
  `pro_rad2` and `obl_rad2` fail that identity in 7 of the 14 cases tested (a wrong sign and size in
  one, denormal numbers instead of the oblate values in three), so they agree with the library
  only where they are right.

### Checked, no change needed

- Mathieu functions at large `q`: the modified functions of both kinds satisfy their Wronskian,
  2/π, to 1e-14 up to `q = 10⁴` (orders up to 10); the earlier note that accuracy is lost beyond
  `q ≈ 10³` was wrong. Beyond about `q = 2 × 10⁴`, and at large `z` sooner, Bessel functions of
  high order overflow in the product series and the result is NaN. The book entry has the table.
- The quasi-Monte Carlo "seed-stable stream" item was already possible: every such function
  takes the random generator as an argument.

## [2.26.0] - 2026-11-29

### Changed

- `linalg`: the level-1 kernels of the factorisations (`axpy_sub` and `dot_conj`, used by LU,
  Cholesky, Hessenberg reduction and the triangular solves) are compiled a second time with AVX2
  and chosen at run time where the processor has it. AVX2 only widens the vectors, so results are
  bit for bit unchanged. Small solves and inverses are 10–20 % faster; the README has the
  benchmark table against OpenBLAS for n up to 1024.
- Investigated and recorded in #9 and #10 without a code change: deferring the update of
  `Zᵀ` and of the rows and columns outside the active block until many sweeps have been chased
  (about 12 % at n = 1024, none at 512, so not adopted), a larger or smaller leaf for the
  column-major LU panel, and compiling the whole crate for the native CPU (no gain for the
  general eigenproblem). The general eigenproblem is limited by the sweeps and Z updates running
  at BLAS-1 speed, and by the unblocked Hessenberg reduction; a multi-bulge window with
  accumulated transformations (`dlaqr5`) and a blocked reduction (`dgehrd`) remain to be done.

## [2.25.0] - 2026-11-29

### Changed

- `linalg::sparse::minimum_degree` is now an approximate minimum degree ordering on a quotient
  graph (elements, absorption, supervariables, approximate degrees; Amestoy, Davis and Duff). On the
  2-D Laplacian its fill is within 6 % of SuperLU's MMD up to 200 × 200 (8 % at 400 × 400 and 12 %
  at 800 × 800) and it orders 400 × 400 in 0.45 s instead of 74 s. The earlier explicit-graph algorithm
  stays as `minimum_degree_exact`. `spsolve` and `Ordering::MinimumDegree` use the new one, so their
  fill is smaller and their results differ in the last digits.
- `nested_dissection` orders its pieces (at most 800 vertices) and its separators by halo minimum
  degree: the vertices still to come take part in the degrees but are not eliminated. Its fill is
  8–18 % lower than before, and it needs as many operations as `minimum_degree` at 800 × 800
  (more below that).
- `colamd` post-orders the assembly tree: the fill is unchanged, each subtree is contiguous.
- Book: `mdbook build` has no warnings from the book's own content (a tilde produced by the
  KaTeX rendering of accents closed a Markdown strikethrough early; the accents are now subscripts).

### Added

- `linalg::sparse::symamd`, the column ordering of a symmetric matrix by the COLAMD machinery.

## [2.24.0] - 2026-11-29

### Added

- `file_io::npz`: NumPy `.npz` archives (`npz_decode`, `npz_encode`, `npz_encode_positional`,
  `npz_encode_zip64`, `NpzArchive`, `read_npz_file`, `write_npz_file`): a ZIP reader and writer
  with stored and deflated members, ZIP64, data descriptors, CRC-32 and size checks, and
  refusals (never panics) for encrypted members, other compression methods, unsafe or repeated
  names, truncation and decompression bombs. Archives written by `numpy.savez`,
  `numpy.savez_compressed` and Python's `zipfile` read to exactly what `numpy.load` returns, and
  NumPy reads the library's.
- `file_io::npy` reads half-precision (`<f2`) arrays, widened exactly to single precision.
- `file_io::deflate::inflate_limited`, which stops a stream expanding past a given size.

### Fixed

- `npy_decode` returns an error, rather than panicking, for a malformed shape or one whose
  product overflows.

## [2.23.0] - 2026-11-29

### Added

- `file_io::matlab4`: MATLAB level-4 MAT-files, read in either byte order and written
  little-endian (`mat4_decode`, `mat4_encode`, `read_mat4_file`, `write_mat4_file`), with real and
  complex sparse matrices, text and the six numeric types; `mat_version` and `mat_decode_any` pick
  the level from the first bytes. Writing back what SciPy wrote gives SciPy's bytes.
- `file_io::idl`: IDL `.sav` files (`idl_decode`, `read_idl_file`, `IdlSave`, `IdlValue`): every
  scalar type, arrays of up to eight dimensions, strings, structures (nested, arrays of,
  inherited), pointers and object references resolved through the heap, compressed files and the
  descriptive records. All 47 files of SciPy's test suite read to exactly what `readsav` returns.
- Book: "Scientific data files" gains the level-4 and IDL formats and rows in the SciPy interchange table.

## [2.22.0] - 2026-11-29

### Added

- `linalg::sparse`: sparse direct solver orderings and preconditioners.
  - `colamd`, the column approximate minimum degree ordering (the default of SciPy's `splu`), for
    unsymmetric and rectangular matrices; its fill is within about 1 % of SuperLU's on grids.
  - `nested_dissection`, a multilevel graph-bisection ordering with a vertex separator from a minimum
    vertex cover of the cut; on grids it needs 13–28 % fewer operations than minimum degree from
    200 × 200 up, and it orders 400 × 400 in 2 s against 74 s.
  - `SparseLu::factor_with_order` (any column order, validated), and `SparseLu::flops`.
  - `IncompleteCholesky` with `ic0`, `ic0_shifted` and `ict`: incomplete Cholesky preconditioners for
    conjugate gradients, with Manteuffel's shift on breakdown. Implements `LinearOperator`.
- Book: "Sparse matrices and iterative solvers" gains COLAMD, nested dissection and incomplete
  Cholesky, with SuperLU comparisons, scaling tables and a figure of the dissection order.

## [2.21.1] - 2026-11-22

### Changed

- Every crate's `homepage` is now the project home page, <https://jwkunz.github.io/lib_jsl/>,
  which leads to the API reference and the technical documentation (the book); it was the book's
  address. The home page itself is redesigned: two clear entry points, installation, and the API
  reference by crate.
- The umbrella crate packages only its source, README, licence and changelog.

## [2.21.0] - 2026-11-22

### Changed

- `linalg`: the general eigenproblem (`eig`, `eigvals`, `schur_real` and everything built on the
  real Schur form) uses aggressive early deflation on active blocks of order 75 and more, with
  the window's undeflated eigenvalues as shifts; about 1.4–1.5 times faster at n = 256–512.
- `linalg`: small Cholesky factorisations (n ≤ 64) skip blocking.

### Fixed

- `linalg`: swaps of diagonal blocks in Schur-form reordering (`schur_sorted`, `ordqz`) are
  rejected, as in LAPACK's `dlaexc`, when they would not be accurate, instead of forcing the
  off-diagonal block to zero.

## [2.20.0] - 2026-11-21

### Added

- `special_functions::mathieu`: `mathieu_a`, `mathieu_b`, `mathieu_cem`, `mathieu_sem` and the
  modified functions `mathieu_modcem1`, `mathieu_modcem2`, `mathieu_modsem1`, `mathieu_modsem2`.
- `special_functions::parabolic_cylinder`: `pbdv`, `pbvv` and `pbwa`; `D_v` by an integral
  representation and recurrence, accurate where SciPy's series cancels.
- `special_functions::spheroidal`: `pro_cv`, `obl_cv`, `pro_ang1`, `obl_ang1`, `pro_rad1`,
  `obl_rad1` (Flammer's normalisation, as SciPy).
- Book: a new entry, "Mathieu, parabolic cylinder and spheroidal wave functions".

## [2.19.0] - 2026-11-20

### Added

- `interpolation::one_d::fitpack`: `make_splrep_periodic`, periodic smoothing splines (SciPy's
  `make_splrep(bc_type='periodic')`), with SciPy's knots.
- `interpolation::two_d::smooth_bivariate`: `bisplrep` (smoothing surfaces for scattered data),
  `bisplrep_lsq` (least-squares surfaces on given knots, SciPy's `task=-1`) and
  `SmoothBivariateSpline` with `evaluate` and `evaluate_grid`.
- `integration::ivp`: `solve_ivp_sparse` with `SparseJacobian` (an analytic sparse Jacobian or a
  sparsity pattern for grouped finite differences), factorising the Newton matrices of Radau and
  LSODA with the sparse LU.
- Book: new sections on periodic splines and smoothing surfaces, and on sparse Jacobians.

## [2.18.0] - 2026-11-20

### Added

- `optimization::shgo`: simplicial homology global optimisation with Sobol sampling (SciPy's
  `shgo(sampling_method='sobol')`), returning the global minimum and all resolved local minima,
  with inequality and equality constraints.
- `optimization::qap`: `quadratic_assignment` by Fast Approximate QAP and 2-opt, with SciPy's
  permutations; `qap_score`.
- `optimization` now depends on `lib_jsl_geometry` (for the n-D Delaunay triangulation).
- Book: a new entry, "Global and combinatorial optimisation: shgo and quadratic assignment".

## [2.17.0] - 2026-11-20

### Added

- `geometry::algorithms::hull_nd`: an n-dimensional Quickhull and, built on it, `ConvexHullNd`,
  `DelaunayNd` (with `find_simplex` and `barycentric`), `VoronoiNd`, `HalfspaceIntersection` and
  `SphericalVoronoi` (with `calculate_areas`), SciPy's `scipy.spatial` Qhull wrappers.
- `interpolation::nd::linear_nd`: `LinearNdInterpolator`, SciPy's `LinearNDInterpolator` in any
  dimension.
- Book: a new entry, "Geometry in any dimension: hulls, Delaunay, Voronoi and half-spaces", with
  comparisons against SciPy.

## [2.16.0] - 2026-11-20

### Added

- `optimization::cobyla`: Powell's COBYLA (derivative-free, nonlinear inequality and equality
  constraints) with `CobylaOptions`.
- `optimization::trust_constr`: `trust_constr`, a trust-region interior-point method
  (Byrd-Omojokun SQP on a barrier problem with scaled slacks, damped-BFGS Hessian), SciPy's
  `trust-constr`.
- `optimization::trust_region`: `minimize_trust_krylov`, trust-region Newton with Lanczos (GLTR)
  subproblems from Hessian-vector products, SciPy's `trust-krylov`.
- `optimization::bounded`: `least_squares_lsmr`, the trust-region reflective method with an LSMR
  trust-region solver and any `LinearOperator` Jacobian, SciPy's `tr_solver='lsmr'`.
- `linalg::sparse`: `lsmr` with `LsmrOptions` and `LsmrResult` (Fong and Saunders), SciPy's
  `scipy.sparse.linalg.lsmr`.
- Book: new sections on COBYLA, trust-constr, trust-krylov and LSMR, with comparisons against SciPy.

## [2.15.0] - 2026-11-20

### Added

- `machine_learning::unsupervised::clustering`: `Dendrogram::inconsistent` (SciPy's
  `inconsistent`), `Dendrogram::optimal_leaf_ordering` and `leaf_path_length` (Bar-Joseph,
  Gifford and Jaakkola's exact dynamic programme), `Dendrogram::leaves` (`leaves_list`),
  `to_linkage_matrix` and `from_linkage_matrix` (SciPy's linkage format), and `whiten`.
- `dsp::continuous::zpk`: `ZerosPolesGain`, a continuous- or discrete-time system in factored
  form, with `freqresp` and `bode` evaluated factor by factor, `lsim`, `step`, `impulse`,
  `dlsim`, `dstep`, `dimpulse`, `to_tf`, `to_ss` and `to_discrete`.
- `core::codata`: SciPy's CODATA 2022 table of 445 named constants with units and
  uncertainties (`physical_constant`, `value`, `unit`, `precision`, `find`).
- Book: new sections on inconsistency and leaf order, `ZerosPolesGain`, and CODATA look-up, with
  comparisons against SciPy.

### Fixed

- `constants::physics::RYDBERG` and `HARTREE` are now CODATA's values; computed from rounded
  α and mₑ they were off by about 1e-11 relative, ten times R∞'s uncertainty. `RYDBERG_ENERGY`
  follows `HARTREE`.

## [2.14.0] - 2026-11-20

### Added

- `statistics::mvn_cdf`: multivariate normal and t distribution functions
  (`MultivariateNormal::cdf`, `cdf_between`, `MultivariateT::cdf`, `cdf_between`, with
  `MvCdfOptions`) by Genz's randomised lattice rules, with the exact bivariate normal
  `bivariate_normal_upper`; Dunnett's many-to-one test (`dunnett`).
- `statistics::multivariate`: `MultivariateNormal::new_allow_singular` and `rank` for singular
  covariances (SciPy's `allow_singular=True`).
- `statistics::qmc_normal`: `MultivariateNormalQmc`, normal samples from a Sobol sequence by
  the inverse or Box-Muller transform.
- `random::qmc`: `PoissonDisk` (Bridson's algorithm), with `Hypersphere`.
- Book: a new entry, "Multivariate distribution functions and quasi-Monte Carlo sampling", with
  comparisons against SciPy.

## [2.13.0] - 2026-11-20

### Added

- `linalg`: the real QZ algorithm (`qz_real`, SciPy's `qz(output='real')`); reordered Schur
  forms (`schur_sorted`, `schur_sorted_complex`, SciPy's `schur(sort=...)`) and generalised
  Schur forms (`ordqz`, `ordqz_complex`), with `EigenSort` for SciPy's `'lhp'`, `'rhp'`,
  `'iuc'`, `'ouc'` or any predicate.
- `ffts::fftlog`: `hfft` and `ihfft`, and the fast Hankel transform `fht`, `ifht` and
  `fhtoffset` (FFTLog), with a complex log-gamma function.
- Book: a new entry, "Real QZ, reordering and Hankel transforms", with comparisons against SciPy.

## [2.12.0] - 2026-11-19

### Added

- `file_io::matrix_market`: Matrix Market files (`mm_decode`, `mm_encode`, `mm_info`), coordinate
  and array formats, every field and symmetry.
- `file_io::matlab`: MATLAB level-5 MAT-files (`mat_decode`, `mat_encode`, `mat_whos`), either
  byte order, compressed or not, with numeric, logical, character, sparse, cell and structure
  variables.
- `file_io::harwell_boeing`: Harwell-Boeing sparse matrix files (`hb_decode`, `hb_encode`).
- `file_io::netcdf`: NetCDF-3 classic and 64-bit-offset files with record variables
  (`netcdf_decode`, `netcdf_encode`).
- `file_io::fortran`: Fortran unformatted sequential records with 4- or 8-byte markers.
- `file_io::arff`: ARFF files (`arff_decode`, `arff_encode`).
- Book: a new entry, "Scientific data files", with exchange tests against `scipy.io` in both
  directions.

## [2.11.0] - 2026-11-19

### Added

- `root_finding::minpack`: a port of MINPACK's Levenberg-Marquardt (`lmder`, `lmdif`) as
  `leastsq` and `root_lm` (SciPy's `leastsq` and `root(method="lm")`), with SciPy's iterations
  and evaluation counts.
- `optimization::bounded::least_squares_dogbox`: SciPy's dogbox method for bounded least
  squares, step for step.
- `optimization::milp`: mixed-integer linear programming by best-bound branch and bound on
  `LinearProgram`.
- `optimization::tnc::minimize_tnc`: bound-constrained truncated Newton with finite-difference
  Hessian-vector products.
- Book: a new entry, "Levenberg-Marquardt for systems, mixed-integer programming and truncated
  Newton", with comparisons against SciPy.

## [2.10.0] - 2026-11-19

### Added

- Geometry: `align_vectors` (Kabsch/Wahba, with weights and an infinite primary weight),
  `rotation_mean`, `orthogonal_procrustes` and `procrustes`, `geometric_slerp`;
  `Rotation3::from_rotvec`, `as_rotvec`, `from_mrp`, `as_mrp`, `from_uniform` and `random`;
  `directed_hausdorff` and `hausdorff_distance`; `KdTree::query_pairs` and `count_neighbors`;
  `PeriodicKdTree` for periodic boxes.
- Graph: `johnson`, `yen` (k shortest loopless paths), `maximum_bipartite_matching`
  (Hopcroft-Karp), `min_weight_full_bipartite_matching`, `structural_rank` and `laplacian`.
- Book: two new entries, "Rotation fitting, Procrustes analysis and Hausdorff distance" and
  "Matchings, k shortest paths and Laplacians", with comparisons against SciPy.

## [2.9.0] - 2026-11-19

### Added

- `interpolation::one_d::fitpack`: smoothing splines with automatically placed knots,
  `make_splrep` (FITPACK's `curfit`), `make_splprep` for parametric curves (`parcur`) and
  `generate_knots`, with the same knots as SciPy's `make_splrep` and coefficients agreeing to
  rounding.
- `interpolation::one_d::bpoly::BPoly`: piecewise polynomials in the Bernstein basis, with
  `from_derivatives`, derivatives, antiderivatives, integrals, degree elevation and conversion to
  and from the power basis.
- Book: a new entry, "Smoothing splines with automatic knots", with comparisons against SciPy.

## [2.8.0] - 2026-11-19

### Added

- Special functions: the Faddeeva function `wofz` (accurate in both parts near the real axis)
  and `voigt_profile`; the Struve functions `struve_h` and `struve_l`; the Kelvin functions
  `kelvin`, `ber`, `bei`, `ker`, `kei` and their derivatives; the Hankel functions `hankel1`,
  `hankel2`, `hankel1e` and `hankel2e`; and the Bessel zeros `jn_zeros`, `jnp_zeros`,
  `yn_zeros` and `ynp_zeros`.
- Root finding: `halley` (SciPy's `newton` with `fprime2`) and `fixed_point` with
  Steffensen's Δ² acceleration (`FixedPointMethod`).
- Optimisation: `brute` grid search with an optional Nelder-Mead finish,
  `isotonic_regression` (pool adjacent violators), `approx_fprime` and `check_grad`.
- Book: three new entries, "Faddeeva, Struve, Kelvin and Hankel functions", "Halley's method
  and fixed points" and "Brute force, isotonic regression and gradient checks", with
  comparisons against SciPy.

## [2.7.0] - 2026-11-19

### Added

- `distributions::Rice`, accurate in both tails and for strong signals (where SciPy's moments are
  NaN), with maximum-likelihood fitting.
- `multivariate`: `MultivariateNormal`, `MultivariateT`, `Dirichlet`, `Wishart`, `InvWishart`
  and `Multinomial`, with densities, moments, entropies and sampling.
- `goodness_of_fit`: the Cramér-von Mises tests, `cramervonmises` and `cramervonmises_2samp`
  (exact p-values by lattice-path counting for small samples).
- `comparisons::brunnermunzel` and `comparisons::monte_carlo_test`.
- `posthoc`: the `StudentizedRange` distribution and `tukey_hsd` (Tukey-Kramer and Games-Howell),
  with simultaneous confidence intervals.
- `contingency`: `odds_ratio` (conditional and sample, with exact and Woolf intervals),
  `relative_risk` (Katz's interval) and `association` (Cramér's V, Tschuprow's T, Pearson's C).
- Book: a new entry, "Multivariate distributions and further tests", with comparisons against
  SciPy.

## [2.6.0] - 2026-11-19

### Added

- `eigh_generalized`: symmetric- (Hermitian-) definite eigenproblems `A x = λ B x` by Cholesky
  reduction, with `B`-orthonormal eigenvectors (SciPy's `eigh(a, b)`).
- `qz` and `eig_generalized`: the generalised complex Schur form by the QZ algorithm, and
  generalised eigenvalues (`α`, `β`, `α/β`, infinite where `β = 0`) and unit eigenvectors
  (SciPy's `qz(output='complex')` and `eig(a, b)`).
- Structured matrices, as in `scipy.linalg`: `toeplitz`, `hankel`, `circulant`, `hadamard`,
  `block_diag`, `companion`, `pascal`, `invpascal`, `hilbert`, `invhilbert`, `leslie`, `dft`,
  `convolution_matrix`, `fiedler`.
- Fast solvers: `solve_toeplitz` (Levinson recursion), `solve_circulant` (FFT), `solve_banded`
  (band LU with partial pivoting) and `solveh_banded` (band Cholesky), with SciPy's band storage.
- Book: a new entry, "Generalised eigenproblems and structured matrices", with comparisons
  against SciPy and a timing figure.

### Changed

- `lib_jsl_linalg` depends on `lib_jsl_ffts` (for `solve_circulant`).

## [2.5.0] - 2026-11-19

### Added

- `qr` (full or economic, optionally with column pivoting) and `rq`, with LAPACK's Householder
  conventions, so `Q`, `R` and the pivots agree with SciPy's entry by entry.
- `hessenberg` (`H` and `Q`), and `schur_real`, the real Schur form with its 2 × 2 blocks in
  LAPACK's standard form.
- `ldl`: the Bunch-Kaufman `LDLᵀ`/`LDLᴴ` factorisation of symmetric, Hermitian or complex
  symmetric matrices, lower or upper, returned as SciPy's `ldl` returns it.
- `polar` (right and left), `subspace_angles` (small angles accurate from their sines) and `funm`
  (general matrix functions by the Schur-Parlett recurrence, with SciPy's error estimate).
- Book: a new entry, "Further factorisations", with comparisons against SciPy.

## [2.4.0] - 2026-11-15

### Added

- `sparse::lgmres` and `sparse::LgmresSolver`: LGMRES (Baker, Jessup and Manteuffel), restarted
  GMRES augmented with error approximations from earlier cycles, reproducing SciPy's `lgmres`
  product for product. The stateful solver keeps its augmentation vectors between solves.
- `InnerSolver::Lgmres` for `newton_krylov`: SciPy's default inner solver, with the augmentation
  vectors carried across Newton iterations; it reproduces SciPy's iterations and evaluations.

### Changed

- `quad_weighted` with `Weight::Cos` or `Weight::Sin` on a finite interval uses adaptive
  Filon-Clenshaw-Curtis quadrature: `f` alone is interpolated at Chebyshev points and the
  oscillation is integrated exactly through modified moments. The cost no longer grows with the
  frequency, and is below QUADPACK's on the book's tests (33 and 147 evaluations against 75 and
  225; previously 1722 and 2457).
- `SobolSequence` supports all 21201 dimensions of Joe and Kuo's table, as SciPy does (up from
  1111), stored as a compact binary file decoded on first use.

## [2.3.0] - 2026-11-15

### Added

- `root_finding::newton_krylov` with `NewtonKrylovOptions`, `NewtonKrylovResult` and
  `InnerSolver::{Gmres, Bicgstab}`: SciPy's Jacobian-free Newton-Krylov solver for large nonlinear
  systems, with finite-difference Jacobian-vector products, Eisenstat-Walker forcing terms, an
  Armijo line search and an optional preconditioner. With GMRES it reproduces SciPy's iterations
  and function evaluations.
- `SobolSequence::scrambled` (linear matrix scrambling and a digital shift) and
  `HaltonSequence::scrambled` (random digit permutations), as SciPy's `qmc.Sobol` and
  `qmc.Halton` with `scramble=True`.
- `random::qmc`: `latin_hypercube`, `discrepancy` (centered, wrap-around, mixture and L²-star,
  as `qmc.discrepancy`) and `scale`.

### Changed

- `SobolSequence` supports 1111 dimensions (Joe-Kuo direction numbers), up from 21.

## [2.2.0] - 2026-11-15

### Added

- `sparse::eigs` with `EigsWhich` (largest or smallest magnitude, real part or imaginary part),
  `EigsOptions` and `EigsResult`: a few eigenvalues and eigenvectors of a large nonsymmetric
  operator, SciPy's `eigs`, by the Krylov-Schur method (restarted Arnoldi) in real arithmetic.
- `sparse::eigs_shift_invert`: the eigenvalues nearest a real shift, through a sparse LU
  factorisation of `A − σI`.
- Book: a section on the Arnoldi process and Krylov-Schur restarts in "Sparse matrices and
  iterative solvers", with comparisons against ARPACK and the exact spectra.

## [2.1.0] - 2026-11-14

### Added

- `solve_ivp_explicit` with `ExplicitMethod::{Rk45, Dop853}` and `ExplicitOptions`: SciPy's explicit
  Runge-Kutta methods, step for step, including DOP853's order-7 dense output, backward
  integration (`t1 < t0`) with events, and per-component absolute tolerances.
- `quad_vec`: adaptive quadrature of vector-valued integrands on finite and infinite intervals
  with a shared mesh, the 2-norm or max norm, break points and the Gauss-Kronrod or trapezoid
  rule, reproducing SciPy's evaluations and subdivisions.
- `quad_weighted` with `Weight::{Cos, Sin, Algebraic, Cauchy}`: the weighted integrals of SciPy's
  `quad(weight=…)`, including Fourier integrals on `[a, ∞)` by Wynn's ε algorithm,
  algebraic-logarithmic endpoint singularities and Cauchy principal values.
- Book: a new entry, "Vector integrands and weighted quadrature", and a section on RK45 and
  DOP853 in "Radau, LSODA and event location", with work-precision comparisons against SciPy.

## [2.0.0] - 2026-11-14

A stabilisation release with no new algorithms. See the book's
[API conventions and migration guide](https://jwkunz.github.io/lib_jsl/book/foundations/api-conventions.html).

### Changed (breaking)

- One error type: every fallible public function returns `Result<_, ErrorsJSL>`. The scalar and
  system root finders and the geometry constructors and editors, which returned
  `Result<_, String>`, now return `ErrorsJSL`.
- `ErrorsJSL` and `LinalgError` are `#[non_exhaustive]`; `ErrorsJSL` gains the variants
  `LinearAlgebra(String)` and `Message(String)`.
- Result structs named `…Result` (35 of them) are `#[non_exhaustive]`: fields can be read but the
  structs cannot be built with literals outside their crate (`TestResult::new` is provided).
- Uniform result field names: `function_evaluations` and `evaluations` become `nfev`
  (`BoundedResult`, `OdeSolution`, `SystemRootResult`, `MonteCarloResult`,
  `QuasiMonteCarloResult`, `CubatureResult`, `PathIntegral`); `DerivativeResult::success` becomes
  `converged`.

### Removed

- The 1.x deprecated functions `calculate_midpoints`, `runge_kutta_4`, `dormand_prince`,
  `dormand_prince_step` and `dormand_prince_adaptive_step`.

### Added

- `ErrorsJSL` implements `Display`, `std::error::Error`, `Clone`, `PartialEq` and `Eq`, and converts
  from `String` and from `LinalgError` (so `?` works across crates and into `Box<dyn Error>`).
- `Default` for `MetropolisOptions` (an empty `proposal_scale` means 1 per coordinate).
- `TestResult::new`.
- Book page "API conventions and the 2.0 migration guide".

## [1.20.0] - 2026-11-14

### Added

- `lib_jsl_dsp::discrete::partial_fractions`: `residue`, `residuez`, `invres`, `invresz`,
  `unique_roots`, `roots`, `deconvolve`, `tf2zpk` and `zpk2tf`, ported from SciPy.
- `lib_jsl_dsp::continuous::lti`: `ss2zpk`, `zpk2ss`, `pade_delay` and
  `ContinuousStateSpace::default_response_times` (SciPy's automatic step and impulse grid).
- `lib_jsl_dsp::discrete::signal_tools::zoom_fft`.
- `lib_jsl_dsp::discrete::waveforms`: `chirp` (linear, quadratic, logarithmic, hyperbolic),
  `sweep_poly`, `gausspulse`, `sawtooth`, `square_wave` and `unit_impulse`.
- Book entry "Partial fractions, zoom FFT and waveforms", compared against SciPy.

## [1.19.0] - 2026-11-14

### Added

- `lib_jsl_optimization::assignment::linear_sum_assignment`, a port of SciPy's shortest
  augmenting path solver (identical assignments, ties included).
- `lib_jsl_optimization::trust_region::minimize_trust_region` with Steihaug CG (`trust-ncg`),
  dogleg and Moré-Sorensen (`trust-exact`) subproblems, ported from SciPy (identical iterates).
- `lib_jsl_optimization::global`: `basinhopping`, `dual_annealing` and `direct` (DIRECT-L).
- Book entry "Assignment, trust regions and global optimisation", compared against SciPy.

## [1.18.0] - 2026-11-14

### Added

- `lib_jsl_linalg::sparse`: a `minimum_degree` fill-reducing ordering (now the default of
  `spsolve`, within 3–11 % of SuperLU's MMD fill), incomplete LU preconditioners `Ilu::ilu0` and
  `Ilu::ilut`, `expm_multiply` (Al-Mohy and Higham, as SciPy) and `eigsh_shift_invert` for
  eigenvalues near a shift.
- The sparse book entry gains sections on minimum degree, incomplete LU, the action of the matrix
  exponential and shift-invert, each compared with SciPy.

### Changed

- `spsolve` orders by minimum degree instead of reverse Cuthill-McKee.

## [1.17.0] - 2026-11-14

### Added

- `lib_jsl_interpolation::one_d::ppoly::PPoly`: piecewise polynomials with derivatives,
  antiderivatives, integrals, roots and `solve`; `PPoly::cubic_hermite` (SciPy's
  `CubicHermiteSpline`), `PPoly::from_spline`, and `PiecewiseHermite::to_ppoly` for PCHIP and
  Akima.
- `KroghInterpolator` (values and derivatives of any order) and `makima`.
- `RectBivariateSpline` (odd degrees, `s = 0`) with partial derivatives and integrals.
- Scattered 2-D data on a Delaunay triangulation: `LinearNDInterpolator`,
  `CloughTocher2DInterpolator` with `estimate_gradients_2d_global`, `NearestNDInterpolator` (any
  dimension) and `griddata`.
- `RbfInterpolator`: radial basis functions in any dimension with SciPy's eight kernels,
  polynomial tails and smoothing.
- Book entry "Piecewise polynomials, Hermite data and scattered interpolation", compared against
  SciPy.

### Changed

- `akima` now uses SciPy's weights, cutoff and fill value exactly.

## [1.16.0] - 2026-11-14

### Added

- `lib_jsl_ffts::helpers`: `fftfreq`, `rfftfreq`, `next_fast_len`, `ifftshift` (and 1-D
  `fftshift_1d`/`ifftshift_1d`), N-dimensional real FFTs `rfftn`/`irfftn`, and N-dimensional
  `dctn`/`idctn`/`dstn`/`idstn`, following `scipy.fft`.
- `lib_jsl_special_functions`: `logsumexp` (also signed), `softmax`, `log_softmax`, `logit`,
  `expit`, `log_expit`, `log_ndtr`, `boxcox`, `boxcox1p`, `inv_boxcox`; `polygamma`,
  `multigammaln`, `bernoulli`, `euler`; and `gammaincinv`, `gammainccinv`, `betaincinv` by
  Halley's method.
- `lib_jsl_statistics`: `linregress`, `theilslopes` (with Sen's interval), `siegelslopes`;
  `trim_mean`, `zscore`, `mode`; `circmean`, `circvar`, `circstd`; the maximum-likelihood
  `boxcox` with `boxcox_llf` and `boxcox_normmax`; and `pdist`, `cdist` and `squareform` with 13
  metrics.
- Book entries "Log-domain functions and inverse incomplete integrals" and "More descriptive
  statistics and robust regression", and a section on the FFT helpers, all compared against
  SciPy.

## [1.15.0] - 2026-11-14

### Added

- Sparse linear algebra in `lib_jsl_linalg::sparse`, following `scipy.sparse` and
  `scipy.sparse.linalg`: COO, CSR and CSC matrices (assembly with summed duplicates, products,
  transposes, sums, `diags`); a sparse LU with partial pivoting (Gilbert-Peierls) and `spsolve`;
  `reverse_cuthill_mckee` and `bandwidth`; the Krylov solvers `cg`, `minres`, `gmres`, `bicgstab`
  and `lsqr` on any `LinearOperator`, with a Jacobi preconditioner; and `eigsh` and `svds` by
  Lanczos and Golub-Kahan bidiagonalisation with full reorthogonalisation and deflation, which
  finds repeated eigenvalues.
- Book entry "Sparse matrices and iterative solvers", compared against SciPy, with convergence
  curves, the effect of preconditioning and restarts, and fill-in under several orderings.

## [1.14.0] - 2026-11-14

### Added

- Sampled-data integration in `lib_jsl_integration::sampled`, following `scipy.integrate`:
  `trapezoid`, `simpson` (unequal spacing, Cartwright's even-length correction), `romb`,
  `cumulative_trapezoid` and `cumulative_simpson`.
- Adaptive derivatives with error estimates in `lib_jsl_derivatives::adaptive` (Ridders'
  extrapolation): `derivative`, `jacobian` and `hessian`, the counterparts of
  `scipy.differentiate`.
- Book entries "Integrating sampled data" and "Adaptive derivatives", compared against SciPy.

## [1.13.0] - 2026-11-14

### Added

- `lib_jsl_linalg`: `sqrtm` (Schur method), `logm` (inverse scaling and squaring with an [8/8]
  Padé approximant) and `fractional_matrix_power`; `pinv`, `matrix_rank`, `null_space`, `orth`,
  `norm` (Frobenius, nuclear, 1, 2, ∞ and their minima) and `cond`, following SciPy and NumPy.
- Book entry "Matrix functions, subspaces and norms", compared against SciPy and NumPy, with the
  effect of the truncation tolerance on a pseudoinverse.

## [1.12.0] - 2026-11-14

### Added

- Signal-processing utilities in `lib_jsl_dsp::discrete::signal_tools`, following `scipy.signal`:
  `group_delay`, `minimum_phase` (homomorphic), `firls`, `decimate` (Chebyshev I, zero-phase or
  causal), `resample` (FFT), `medfilt`, `envelope`, `csd` and `coherence`.
- Book entry "Signal-processing utilities", compared against SciPy, with a minimum-phase
  conversion.

## [1.11.0] - 2026-11-14

### Added

- Normality tests in `lib_jsl_statistics::normality`, following `scipy.stats`: `shapiro`
  (Royston's AS R94), `anderson_normal`, `jarque_bera`, `normaltest`, `skewtest` and
  `kurtosistest`.
- More tests in `lib_jsl_statistics::comparisons`: `levene`, `bartlett`, `fligner`, `kruskal`,
  `friedman`, `wilcoxon` (exact, sign enumeration or normal approximation, as SciPy chooses),
  `fisher_exact`, `binomtest`, `permutation_test` (exact or randomised), and `adjust_p_values`
  (Bonferroni, Holm, Benjamini-Hochberg, Benjamini-Yekutieli).
- Book entry "More hypothesis tests", compared against SciPy, with the power of the normality tests
  and false discoveries under each adjustment.

## [1.10.0] - 2026-11-14

### Added

- Probability distributions as objects in `lib_jsl_statistics::distributions`, following
  `scipy.stats`: the traits `ContinuousDistribution` (pdf, logpdf, cdf, sf, ppf, isf, moments,
  median, interval, log-likelihood, sampling by inversion), `DiscreteDistribution` and `Fit`, with
  20 continuous distributions (normal, uniform, exponential, gamma, beta, chi-squared, Student's
  t, F, log-normal, Weibull, Cauchy, Laplace, logistic, Pareto, Rayleigh, Gumbel, generalised
  extreme value, truncated normal, von Mises, skew-normal) and 5 discrete ones (binomial, Poisson,
  geometric, negative binomial, hypergeometric).
- Maximum-likelihood fitting: closed forms and score equations (gamma, beta, Weibull, Gumbel,
  von Mises, negative binomial…) where they exist, Nelder-Mead otherwise; `owens_t` and `trigamma`.
- Book entry "Probability distributions", compared against SciPy, with model choice by AIC.

### Fixed

- A clippy warning in `minimize_lbfgsb`.

## [1.9.0] - 2026-11-14

### Added

- Bound-constrained optimisation in `lib_jsl_optimization::bounded`, following `scipy.optimize`:
  `minimize_lbfgsb` (L-BFGS-B: generalised Cauchy point, subspace minimisation and a line search
  capped at the bounds); `least_squares_bounded` (a port of the trust-region reflective
  `least_squares` with the exact solver) with the linear, soft-ℓ1, Huber, Cauchy and arctan losses;
  `lsq_linear` (BVLS); and `nnls` (Lawson-Hanson).
- Book entry "Bound-constrained optimisation", compared against SciPy, with robust fits to data
  with outliers.

## [1.8.0] - 2026-11-14

### Added

- `lib_jsl_integration::ivp::solve_ivp`, following `scipy.integrate.solve_ivp`, with two methods:
  Radau IIA of order 5 (a step-for-step port of SciPy's `Radau`) and LSODA-style Adams/BDF
  multistep methods in Nordsieck form with automatic stiffness switching. Every solve returns a
  `DenseOutput`, and `Event` functions are located by Brent's method on it, with direction
  filters and terminal events.
- Book entry "Radau, LSODA and event location", compared against SciPy on stiff and non-stiff
  problems.

## [1.7.0] - 2026-11-14

### Added

- Continuous-time systems in `lib_jsl_dsp::continuous::lti`, following `scipy.signal`:
  `ContinuousStateSpace` with `lsim` (zero-order hold or linear interpolation, exact through the
  matrix exponential), `step`, `impulse`, `freqresp`, `bode` and `discretize` (zero- and
  first-order hold, impulse invariance, the generalised bilinear transform, Tustin and Euler);
  `tf2ss`, `ss2tf`, `poly_from_roots` and `unwrap`; and `place_poles` (Kautsky-Nichols-Van Dooren)
  for any number of inputs.
- Book entry "Continuous-time systems", compared against SciPy, with step and Bode responses, the
  accuracy of each discretisation and an inverted pendulum balanced by pole placement.

## [1.6.0] - 2026-11-14

### Added

- B-splines in `lib_jsl_interpolation::one_d::b_spline`, following `scipy.interpolate`: `BSpline`
  (evaluation, derivatives, antiderivatives, integrals, extrapolation modes and the design matrix),
  `make_interp_spline` of any degree with not-a-knot, natural, clamped, periodic or given-derivative
  end conditions, `make_lsq_spline`, and `make_interp_curve` for parametric curves.
- `make_smoothing_spline` in `one_d::smoothing_spline`: the cubic smoothing spline with an optional
  smoothing parameter chosen by generalised cross-validation, in `O(n)` per evaluation.
- Book entry "B-splines and smoothing splines", compared against SciPy, with the convergence of
  each end condition and smoothing by GCV.

## [1.5.0] - 2026-11-14

### Added

- `StateSpace::new_standard`, the textbook and SciPy convention `y[k] = C x[k] + D u[k]` (the output
  read before the state is updated), so a model given to `scipy.signal.dlsim` as `(A, B, C, D)` is
  entered unchanged ([#19](https://github.com/jwkunz/lib_jsl/issues/19)).
- `OutputConvention`, `StateSpace::with_convention`, `StateSpace::convention`, and
  `StateSpace::to_standard`, which converts a model built with `new` to `(A, B, C A, C B + D)`.
- Matrix functions and equations in `lib_jsl_linalg`, following `scipy.linalg`: `expm` (scaling
  and squaring with Padé approximants), `schur_complex`, `solve_sylvester`,
  `solve_continuous_lyapunov` and `solve_discrete_lyapunov` (Bartels-Stewart), and
  `solve_continuous_are` (matrix sign function) and `solve_discrete_are` (structure-preserving
  doubling), both polished by Newton steps.
- Book entry "Matrix functions and matrix equations", compared against SciPy, with an LQR design
  and the steady state of a Kalman filter.

### Changed

- `StateSpace::new` keeps its behaviour (the state updated before the output is read); its
  documentation now names the convention and points to `new_standard`. The controls entry in the
  book uses the standard convention and compares both constructors with SciPy.

## [1.4.0] - 2026-11-14

### Added

- Fourier-domain filters in `lib_jsl_dsp::discrete::image::fourier`: `fourier_gaussian`,
  `fourier_uniform`, `fourier_ellipsoid` and `fourier_shift` on full or real-FFT spectra (SciPy's
  `n`), with `frequencies` and the convenience `fourier_filter` for real images.
- Book entry "Fourier-domain filters", compared against `scipy.ndimage`, with the cost and accuracy
  of Fourier against spatial Gaussian smoothing and of phase-ramp against spline shifts.

## [1.3.0] - 2026-11-14

### Added

- Image morphology in `lib_jsl_dsp::discrete::image::morphology`: binary erosion, dilation, opening,
  closing and hole filling; greyscale erosion, dilation, opening, closing, top-hats and the
  morphological gradient; structuring elements `cross`, `square` and `disk`.
- Distance transforms in `image::distance`: the exact Euclidean transform (Felzenszwalb and
  Huttenlocher) with its feature transform and anisotropic sampling, and the chamfer transforms.
- Connected-component labelling and region measurements in `image::labelling`: `label` and `regions`
  (area, bounding box, centroid, intensity sum, mean, extremes and centre of mass).
- Rank filters in `image::rank_filters`: `rank_filter`, `median_filter`, `percentile_filter`,
  `minimum_filter` and `maximum_filter`.
- Derivative filters in `image::derivative_filters`: `gaussian_filter` with derivative orders,
  `gaussian_laplace`, `gaussian_gradient_magnitude`, `laplace` and `correlate1d`.
- Geometric transforms in `image::geometric`: B-spline prefiltering and interpolation of orders 0–5,
  `map_coordinates`, `affine_transform`, `shift`, `zoom` and `rotate`.
- `image::boundary::Mode`, SciPy's boundary modes (reflect, mirror, nearest, constant, wrap).
- Book entries "Morphology, distance transforms and labelling" and "Rank filters, derivative filters
  and geometric transforms", with every function compared against `scipy.ndimage`.

## [1.2.0] - 2026-11-13

### Added

- Second-order sections in `lib_jsl_dsp::discrete::filters::iir::sos`: `zpk2sos` (SciPy's pairing and
  ordering), `tf2sos`, `sos2tf`, `sosfilt` and `sosfilt_zi`.
- Zero-phase filtering in `lib_jsl_dsp::discrete::filters::iir::zero_phase`: `lfilter`, `lfilter_zi`,
  `filtfilt` and `sosfiltfilt`, with SciPy's odd, even and constant padding.
- Peak finding in `lib_jsl_dsp::discrete::peaks`: `find_peaks` (height, threshold, distance,
  prominence, width and plateau criteria), `peak_prominences`, `peak_widths` and `local_maxima`.
- Book entries "Second-order sections and zero-phase filtering" and "Peak finding", with SciPy
  comparisons: filtering agrees to rounding, and `find_peaks` returns identical peaks and properties.

## [1.1.0] - 2026-11-13

### Changed

- The book was revised for clarity and teaching flow after feedback from early readers.
  Derivations now show their intermediate steps, terms are defined where they are first used,
  and most entries gained small worked examples. The DSP chapters share a new background
  section on frequency responses and transfer functions, "How to read an entry" has a study
  guide, and "Writing an entry" records the conventions. Notes about the library's own development
  history were moved out of the chapters (see Fixed below). No code or generated figure changed.

### Performance

- `least_squares` (in `lib_jsl_linalg`) computes only the singular values of `R` for its report,
  instead of a full SVD with vectors that were discarded. On a 512 × 256 problem this halves the
  time (38 ms to 20 ms single-threaded on a 2.1 GHz Xeon; OpenBLAS takes 12 ms).
- Householder QR with column pivoting is blocked for 192 columns and more (LAPACK's `laqps`): the
  trailing update is deferred within blocks of 32 columns and applied by matrix multiplication.
  It is 1.3× faster at 1024 × 512 and 1.65× faster at 2048 × 1024 (#11).

### Fixed

Defects found and corrected while the book's chapters were first written. The notes were moved here from the
chapters' text; the defects themselves were fixed before this entry.

- **coding**: fixed one problem. The **polar code construction** ranked the bit channels in bit-reversed order, so information bits went on the wrong channels.
- **comms**: fixed one documentation problem: the `KalmanFilter`'s description was attached to its result type, so the filter itself appeared undocumented.
- **em-arrays**: corrected two documentation details: a demonstration compared the dish beamwidth with 1.02 λ/D instead of the exact 1.029 λ/D, and the crate's description omitted most of its contents.
- **em-waves**: found no defects in these modules.
- **filters**: fixed six problems.
  - `remez` did not find the equiripple optimum (its worst error was up to 12 times SciPy's), rejected even lengths, differentiators and Hilbert transformers, and was tested against its own output. It is now a full Parks-McClellan implementation.
  - `buttord`, `cheb1ord`, `cheb2ord` and `ellipord` returned band-stop orders one too high: two of them searched for the optimal passband edges in the wrong direction, and two did not search at all.
  - `generate_derivative_taps` returned the first derivative for every order.
  - The Kaiser window's Bessel function was accurate to only seven digits.
  - `DiscreteLinearFilter` silently assumed $a_0 = 1$.
  - Fourteen modules' descriptions were attached to `use` statements, where the API reference does not show them.
- **foundations**: fixed seven problems.
  - The trailing digits of six **constants** were wrong or truncated.
  - **Unit conversion** ignored case, so `mW` was a megawatt and `kb` a kilobyte. It also treated the torr as the mmHg, and rounded the psi to 13 digits.
  - The **Netpbm, PNG and JPEG decoders** allocated for whatever size a header claimed, so a few bytes could abort the process.
  - The **DEFLATE encoder** expanded incompressible data instead of storing it.
  - The **JPEG decoder** replicated subsampled chroma instead of interpolating it as libjpeg does.
- **geometry**: fixed nine problems.
  - The **Delaunay triangulation** produced overlapping triangles on nearly cocircular points and lost the hull's sliver triangles on thin point sets. It is now a sweep with Lawson flips and error-bounded predicates.
  - The **3D convex hull** took 46 s for 10 000 points on a sphere. It is now Quickhull and takes under 0.1 s. Its documentation had also claimed that points on faces are never vertices.
  - **`Quaternion::to_euler`** returned the wrong roll at a pitch of $-90°$.
  - **`EulerSequence::from_matrix`** returned angles outside its documented ranges, and at gimbal lock split the angle between the first and third axes by rounding noise.
  - **Mesh slicing** reported edges lying in the plane twice, breaking the contours.
  - The documentation of **polygon booleans** said unions cannot have holes, and that of **`CanShear`** described a shear the code does not do.
- **graph**: fixed one problem: the topological sort promised to break ties by vertex index but used a first-in-first-out queue, so its order depended on edge insertion. It now returns the lexicographically smallest order.
- **information**: fixed four problems.
  - The **arithmetic coder** could corrupt inputs over 1 GiB: its 32-bit code range allows a model total of at most $2^{30}$, and larger totals can give a rare symbol an empty interval. It now rescales such models.
  - **Huffman** and **Shannon-Fano** coding spent one bit per byte on single-symbol inputs, which their decoders never needed; a constant file now compresses to its header.
  - The **entropy** of a certain outcome was returned as $-0$.
  - The **crate documentation** described only three compressors.
- **learning**: fixed four problems.
  - An MLP with one input feature and two hidden layers could not be trained: a weight gradient came back column-major and the optimiser panicked reading it as a row-major slice.
  - MLP predictions broadcast inputs with the wrong number of features instead of rejecting them.
  - Gradient boosting predictions panicked on rows with too few features.
  - The Baum-Welch likelihood history was documented as describing the model after each iteration; it describes the model before.
- **number-theory**: fixed nine problems.
  - The integer **Newton square root** looped forever on $n = k^2 - 1$.
  - The **modular power** accepted a zero modulus, because its checks used bitwise NOT, and then panicked; it also overflowed for moduli above about $10^{19}$.
  - The **gcd** could be negative.
  - A negative modulus gave a negative **modular inverse**.
  - **`factorize(0)`** never returned.
  - **Pollard's rho** could overflow for numbers near $2^{64}$, and so could the **segmented sieve** near `u64::MAX`.
  - **`TextCodedInteger`** ordered its digit strings rather than its values, accepted malformed text, and had a wrong `abs_sub` and unimplemented checked operations.
  - The documented **Miller–Rabin bound** quoted the thirteen-base value.
- **random**: uncovered three errors, now fixed: the Poisson sampler returned $-1$ for every rate (one uniform reused, a loop condition inverted); `Histogram` ignored its lower bin edge and panicked at its upper one; and a helper that draws vectors of normal samples returned two extra values for even lengths, which made chi-square samples with even degrees of freedom sum two extra squares.
- **sorting**: fixed quicksort, which took quadratic time on runs of equal keys. Its documentation also called its partition Hoare-style when it was Lomuto's. It now uses Hoare's partition, and falls back to heapsort as introsort does, so even an adversary cannot make it quadratic.
- **special functions**: uncovered three errors, which have been fixed: the Jacobian elliptic function dn was computed as $0/0$ at the quarter period, ${}_0F_1$ lost seven digits to cancellation for large negative arguments, and the Student's $t$ quantile lost six digits of small lower-tail probabilities.
- **spectral**: fixed six problems.
  - Both **polyphase resamplers** held samples instead of interpolating: every output between two inputs was equal. They now compute `upfirdn` exactly.
  - Both **polyphase analysis filter banks** reversed the prototype filter within each block, so their channels had 15–20 dB side lobes instead of 60 dB.
  - The **Dolph-Chebyshev window** was wrong by up to 0.99, from a polynomial of the wrong order and a sign error.
  - The **DPSS window** found the wrong eigenvector for bandwidths above a quarter of the sampling rate.
  - The polyphase **synthesis filter banks** filtered each frame with the analysis prototype's polyphase taps, which does not invert the analysis bank: with the default prototypes the output differed from the input by 18–41%. They now overlap-add through a synthesis filter derived from the reconstruction conditions, and the oversampled banks reconstruct to better than −65 dB. A critically sampled DFT bank cannot reconstruct with a selective prototype at all; the filter bank entry explains why.
  - The **window tests** compared each window with golden files generated by the library itself; they now use SciPy's values.
- **unsupervised**: fixed three problems.
  - The documentation of `KMeans` was attached to a private type alias, so the public struct appeared undocumented.
  - `GaussianMixture` reported the log-likelihood (and BIC and AIC) of the previous parameters when it stopped at the iteration limit.
  - A kernel PCA test claimed a scaling difference between kernel and linear PCA scores that does not exist; the scores are identical.
- **machine learning**: fixed multinomial naive Bayes without smoothing, which dropped a class from the vote (a NaN from $0 \times (-\infty)$) whenever a word unseen in that class was absent from the document.
- **statistics**: fixed the analysis-of-variance p-value, which was computed as $1 - \text{CDF}$ and lost every digit below $10^{-16}$, and documented the accuracy of the two-sample Kolmogorov-Smirnov p-value.
- **image**: fixed one documentation mistake: the support of a complete Hough circle was said to be about 1, but depends on how the circle is drawn.
- **fft**: uncovered three errors, now fixed: Bluestein's algorithm computed its chirp angles $\pi k^2/n$ in floating point and lost five digits at large lengths (taking the default `Fft` with it for every non-power-of-two length); the reference split-radix engine returned wrong results, unnoticed because its tests never checked the error; and the fractional Fourier transform returned $1/n$ of the input energy at non-integer orders.

### Removed

- The `mp3` and `mp3_tables` modules of `lib_jsl_file_io` (`mp3_encode`, `mp3_decode`,
  `mp3_encode_with_model`, `Mp3Audio` and the psychoacoustic models). The codec followed the
  structure of MPEG-1 Layer III but could neither read nor write real MP3 files.

## [1.0.0] - 2026-11-01

The first stable release: every planned algorithm (457 items across 23 library crates, listed
in the book's [catalogue](https://jwkunz.github.io/lib_jsl/book/catalogue.html)) is implemented and tested.

### Added

- `lib_jsl_linalg`, a pure-Rust dense linear algebra crate (LU, Cholesky, Hermitian and general
  eigenproblems, SVD, least squares) whose traits mirror `ndarray-linalg`. It replaces the
  LAPACK bindings, so the library needs no system libraries. Recursive and blocked
  factorisations, compact WY reflector blocks, Francis double-shift QR and a Golub-Kahan SVD put
  it within a small factor of single-threaded OpenBLAS (faster for the SVD and the symmetric
  eigenproblem); one-sided Jacobi remains available through `SvdJacobi`.
- `lib_jsl_linalg_reference` and `lib_jsl_ffts_reference`: readable textbook implementations for
  study, with benchmarks against the production crates.
- An optional `threading` feature for multithreaded matrix multiplication in the
  factorisations, and an optional `serde` feature for geometry types.
- The documentation book (mdBook with KaTeX), with the numerical integration chapter as its
  pilot, published to GitHub Pages with the API reference.

### Changed

- The book's catalogue of algorithms replaces `ROADMAP.md` as the list of what the library
  implements and what it does not cover.

- Dependencies are pinned once in the workspace manifest; `num` was replaced by `num-complex`
  and `num-traits`, and `ndarray-linalg` by `lib_jsl_linalg`.

### Fixed

- The Simpson's 1/3 engine had its 4 and 2 weights swapped; it now also uses a 3/8 tail for an
  even number of points.

[Unreleased]: https://github.com/jwkunz/lib_jsl/compare/v2.21.1...HEAD
[2.21.1]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.21.1
[2.21.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.21.0
[2.20.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.20.0
[2.19.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.19.0
[2.18.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.18.0
[2.17.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.17.0
[2.16.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.16.0
[2.15.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.15.0
[2.14.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.14.0
[2.13.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.13.0
[2.12.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.12.0
[2.11.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.11.0
[2.10.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.10.0
[2.9.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.9.0
[2.8.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.8.0
[2.7.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.7.0
[2.6.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.6.0
[2.5.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.5.0
[2.4.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.4.0
[2.3.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.3.0
[2.2.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.2.0
[2.1.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.1.0
[2.0.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v2.0.0
[1.20.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.20.0
[1.19.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.19.0
[1.18.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.18.0
[1.17.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.17.0
[1.16.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.16.0
[1.15.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.15.0
[1.14.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.14.0
[1.13.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.13.0
[1.12.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.12.0
[1.11.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.11.0
[1.10.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.10.0
[1.9.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.9.0
[1.8.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.8.0
[1.7.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.7.0
[1.6.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.6.0
[1.5.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.5.0
[1.4.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.4.0
[1.3.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.3.0
[1.2.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.2.0
[1.1.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.1.0
[1.0.0]: https://github.com/jwkunz/lib_jsl/releases/tag/v1.0.0
