# Geometry in any dimension: hulls, Delaunay, Voronoi and half-spaces

<div class="entry-summary">

| | |
|---|---|
| **Problem** | Compute convex hulls, Delaunay triangulations and Voronoi diagrams of points in any number of dimensions; intersect half-spaces; build Voronoi diagrams on a sphere; and interpolate scattered data linearly in three or more dimensions |
| **Devised by** | Bradford Barber, David Dobkin and Hannu Huhdanpaa (1996), Quickhull and Qhull; Kenneth Brown (1979) and Herbert Edelsbrunner and Raimund Seidel (1986), Delaunay triangulations as lifted hulls; Boris Delaunay (1934); Georgy Voronoi (1908); Robert Renka (1997), spherical Delaunay and Voronoi |
| **Accuracy** | Combinatorially identical to SciPy's (Qhull's) results on points in general position; volumes, areas and vertices to rounding |
| **Cost** | Hulls: about $O(n \log n)$ for $d \le 3$ and $O(n^{\lfloor d/2 \rfloor})$ in the worst case, as Qhull; Delaunay in $d$ dimensions: a hull in $d + 1$ |
| **Read first** | [Convex hulls and polygon booleans](hulls-booleans.md), [Delaunay triangulations and Voronoi diagrams](delaunay-voronoi.md) |
| **API** | [`ConvexHullNd`](../../api/lib_jsl_geometry/algorithms/hull_nd/struct.ConvexHullNd.html), [`DelaunayNd`](../../api/lib_jsl_geometry/algorithms/hull_nd/struct.DelaunayNd.html) (`find_simplex`, `barycentric`), [`VoronoiNd`](../../api/lib_jsl_geometry/algorithms/hull_nd/struct.VoronoiNd.html), [`HalfspaceIntersection`](../../api/lib_jsl_geometry/algorithms/hull_nd/struct.HalfspaceIntersection.html), [`SphericalVoronoi`](../../api/lib_jsl_geometry/algorithms/hull_nd/struct.SphericalVoronoi.html) (`calculate_areas`); [`LinearNdInterpolator`](../../api/lib_jsl_interpolation/nd/linear_nd/struct.LinearNdInterpolator.html) |

</div>

## Overview

The library's earlier geometry routines are specialised to the plane and to space. `scipy.spatial` wraps Qhull, which works in any dimension, and this entry brings the same reach to the library:

- **`ConvexHullNd`**: hulls of points in $\mathbb R^d$ for any $d \ge 2$, with facet hyperplanes, neighbours, volume and boundary area.
- **`DelaunayNd`**: Delaunay triangulations into simplices, with point location (`find_simplex`) and barycentric coordinates.
- **`VoronoiNd`**: Voronoi diagrams as duals of the triangulations.
- **`HalfspaceIntersection`**: the polytope where a set of linear inequalities holds, its vertices and its non-redundant constraints.
- **`SphericalVoronoi`**: Voronoi diagrams of points on a sphere, with region areas.
- **`LinearNdInterpolator`**: SciPy's `LinearNDInterpolator` in three and more dimensions.

## Where it is used

Hulls, triangulations and Voronoi diagrams in many dimensions appear wherever data have more than three coordinates.

- **Interpolation of scattered data.** Delaunay triangulation of points in 2-D, 3-D or higher gives piecewise-linear interpolation of measurements taken at irregular locations (sensor networks, engine test maps).
- **Optimisation and economics.** Half-space intersection is linear programming's feasible region; the convex hull of attainable outcomes is the set of Pareto-optimal trade-offs.
- **Spherical Voronoi diagrams.** Partitions of the globe by nearest station (weather stations, satellites) use the spherical version.
- **Computational physics.** Phase diagrams and Wulff shapes are convex hulls in composition or energy space.

## History

Quickhull grew out of the planar "quicksort-like" hull algorithms of the 1970s. Barber, Dobkin and Huhdanpaa (1996) generalised it to any dimension, made it robust to rounding by merging nearly coplanar facets, and released it as Qhull, which MATLAB, R, Octave and SciPy all use. Brown (1979) observed that projecting points onto a paraboloid turns circles into planes, so that Delaunay triangulations are lower convex hulls one dimension up; Edelsbrunner and Seidel (1986) made that the standard construction. The duality between half-spaces and points, used to intersect half-spaces by computing a hull, is classical projective geometry.

## The idea

### Quickhull

Start from a simplex of $d + 1$ points, and give every remaining point to a facet it lies outside of. Then repeat:

1. Take a facet with outside points and its farthest point $p$.
2. Find all facets $p$ can see (those with $p$ on their outer side) by a search over facet neighbours.
3. The boundary of the visible region is the *horizon*: a set of ridges (faces of dimension $d - 2$). Delete the visible facets and join $p$ to each horizon ridge, making a cone of new facets.
4. Give the outside points of the deleted facets to the new facets.

When no facet has outside points, the facets form the hull. Each new facet's hyperplane comes from the null space of its $d - 1$ edge vectors, and its orientation from a point inside the first simplex. Points within a small tolerance of a facet count as inside, which is Qhull's default behaviour for coplanar points.

### Delaunay triangulations by lifting

Lift each point $x \in \mathbb R^d$ to $(x, \|x\|^2) \in \mathbb R^{d+1}$. A sphere $\|x - c\|^2 = r^2$ becomes the hyperplane $x_{d+1} = 2c\cdot x - \|c\|^2 + r^2$. So a simplex has an empty circumsphere exactly when its lifted vertices span a lower facet of the lifted hull, a facet with no lifted point beneath it. The Delaunay triangulation is the projection of the lower hull.

**Furthest-site** triangulations use the other side of the lifted hull. A lifted point beneath the *upper* hull has its sphere inside out: a simplex whose lifted vertices span an upper facet has a circumsphere that contains *all* the points, not none. `DelaunayNd::new_furthest_site` keeps those facets (closing the hull from below with a far point where the ordinary one closes it from above). The simplices triangulate the convex hull of the points, using only points that are hull vertices, and are the dual of the farthest-point Voronoi diagram, whose regions are the cells where each point is the *farthest* one. The smallest circle that contains a point set is found among their circumcentres.

Grids and other sets with four or more cospherical points have many valid triangulations. The lifted hull is computed with a perturbation of the lifted coordinate of order $10^{-11}$ in a unit box (Qhull's "joggle"), and then the ties are resolved by a rule that depends only on the points: facets that lie in one hyperplane of the *unjoggled* lifted points are merged into a cell (Qhull's merged facet), and the cell is triangulated by *pulling*: the cell's lexicographically smallest vertex is the apex, each facet of the cell that does not contain it is triangulated the same way from its own boundary, and the pieces are coned to the apex. A grid therefore has all its diagonals running the same way, and the result is the same for any order of the points and for a triangulation grown by `add_points`. It is not Qhull's choice: Qhull fans from an apex fixed by its internal vertex numbering, which gives a checkerboard of diagonals on a grid from `Delaunay` and an irregular pattern when the points are shuffled, and cannot be reproduced without emulating its steps.

### Voronoi diagrams and point location

The Voronoi vertex of each Delaunay simplex is its circumcentre. Each Delaunay edge between two points is a Voronoi ridge between their regions, whose vertices are the circumcentres of the simplices around the edge; a ridge reaches infinity when the edge lies on the hull. `find_simplex` walks from simplex to simplex towards the query point, always crossing the face opposite the most negative barycentric coordinate.

### Half-spaces and spheres

Given half-spaces $a_i \cdot x + b_i \le 0$ and an interior point $c$, the dual point of each half-space is $a_i / (-(a_i\cdot c + b_i))$. A facet of the dual points' hull with hyperplane $n \cdot y + \beta = 0$ corresponds to the vertex $c - n/\beta$ of the intersection. Half-spaces whose dual points are not hull vertices are redundant.

On a sphere, the convex hull of the points is their Delaunay triangulation on the sphere, because every hull facet's plane cuts the sphere in a circle with no point beyond it. Each facet's outward normal, scaled by the radius, is the Voronoi vertex. Region areas follow from the spherical excess of the triangles fanned from each generator.

## Implementation

```rust,ignore
{{#include ../../../crates/geometry/src/algorithms/hull_nd.rs:quickhull}}
```

```rust,ignore
{{#include ../../../crates/geometry/src/algorithms/hull_nd.rs:delaunay_nd}}
```

```rust,ignore
{{#include ../../../crates/interpolation/src/nd/linear_nd.rs:linear_nd}}
```

- Facets of the output are simplices (SciPy's `Qt` convention), but the facets of the polytope are known: coplanar pieces are merged into one *facet group* (`ConvexHullNd::facet_groups`, the indices of the simplices that triangulate each polytope facet; a cube's face is one group of two triangles), and each group is triangulated by the same pulling rule as the Delaunay cells, from the facet's boundary. The triangulation therefore depends only on the points: not on their order, nor on whether the hull was grown by `add_points`, and none of its simplices is flat. The number of facets (distinct hyperplanes) is SciPy's: 6, 8, 10 and 12 for the cubes of dimension 3 to 6, and for lattices and a cube's surface and edges. The number of simplices is SciPy's wherever the triangulation of a facet is forced, which is in 3-D and for sets in general position. A hull's vertices that are not extreme (points on an edge or face) are dropped, after which the hull is rebuilt on the extreme points.
- Qhull's own triangulation of a merged facet in four or more dimensions cannot be reproduced. Its output has flat simplices (zero volume) and depends on its internal vertex numbering: the eight cubic cells of the 4-cube come out as 9, 9, 8, 8, 6, 6, 6, 6 tetrahedra, of which 3, 3, 2, 2, 0, 0, 0, 0 have zero volume (58 simplices in all, against 48 here), and the whole 5-cube has 316 against 240. The same holds for Delaunay cells: the 4-cube is 22 simplices in SciPy (some cubic cells in 5 tetrahedra, some in 6) and 24 here, and the diagonals of a grid alternate in SciPy in a pattern that depends on the grid's size (the cell at the corner has the opposite diagonal on a 3 × 3 grid and on a 4 × 4 grid). Both triangulations are valid and cover the same polytope.
- `VoronoiNd::new_furthest_site` is the dual of the furthest-site triangulation: its vertices are the circumcentres of the furthest-site simplices, only the vertices of the convex hull have regions, and every region is unbounded (checked against `Voronoi(furthest_site=True)`: the same vertices, ridges and non-empty regions).
- `QhullOptions::parse("QJ1e-9 E1e-12")` takes the part of Qhull's option string that this implementation can honour: `QJ[n]` joggles the input by up to $n$ times its extent, which makes degenerate input simplicial (a flat point set gives a sliver hull, not an error), and `E<n>` sets the tolerance for points on a facet. `Qt`, `Qbb`, `Qz`, `Qc`, `Pp` and `Qx` are accepted because they are always on or without effect here; anything else is an error, so that no option is silently ignored. `ConvexHullNd::with_options`, `DelaunayNd::with_options` and `VoronoiNd::with_options` take them.
- `ConvexHullNd::vertices` is sorted; SciPy's is sorted in 3-D and above and counter-clockwise in 2-D.
- In three or more dimensions `VoronoiNd` leaves out ridges from Delaunay edges that belong to a single simplex. Such a ridge has one finite vertex, and Qhull omits it.
- The routines are written for clarity in dense arithmetic; Qhull is faster on large sets.

## In practice

The references are from SciPy 1.17.1 (Qhull 2020.2), written by `book/generator/data/make_geo217_refs.py`:

<p class="caption" id="tab-24-10"><strong>Table 24.10.</strong> Hulls, triangulations, Voronoi diagrams, half-space intersections and scattered-data interpolation against SciPy.</p>

{{#include ../generated/geometry/geo217.md}}

Every combinatorial result agrees with Qhull's: hull facets in two to six dimensions, Delaunay simplices, Voronoi ridges and non-redundant half-spaces. Every computed coordinate agrees to rounding.

The furthest-site triangulation, against `Delaunay(furthest_site=True)` on random points:

<p class="caption" id="tab-24-11"><strong>Table 24.11.</strong> Columns: Points, Simplices, library / SciPy, Sets of simplices.</p>

{{#include ../generated/geometry/rel228_furthest.md}}

The properties that define it hold as well: every circumsphere contains all the points, and the simplices tile the hull (checked for 2-D and 3-D random sets in the library's tests).

![Half-planes and the polygon they bound](../generated/geometry/halfspace_polygon.svg)

<p class="caption" id="fig-24-16"><strong>Figure 24.16.</strong> Twelve random half-planes around the origin and their intersection. Six of them bound the polygon, and the other six are redundant: their dual points fall inside the dual hull.</p>

**Strengths**

- One algorithm serves hulls, triangulations, Voronoi diagrams and half-spaces in any dimension.
- The same combinatorial results as Qhull on points in general position, and a valid triangulation of degenerate sets.
- Point location and barycentric coordinates make the triangulation directly usable for interpolation.

**Weaknesses**

- The size of hulls and triangulations grows like $n^{\lfloor d/2 \rfloor}$ in the worst case, which limits practical use to about eight dimensions.
- Floating-point predicates with a tolerance, not exact arithmetic: points that are nearly but not exactly on a face are judged by the tolerance, and at the noise level (1e-13 for unit coordinates) the vertex set may differ by a point from Qhull's.
- `ConvexHullNd::add_points` grows the hull in place, as Quickhull does (only the new points outside the hull are added, each replacing the facets it sees); `DelaunayNd::add_points` does the same on the lifted hull: the new points are lifted in the frame fixed at construction (the box and the joggle sequence), so the old lifted points do not move, and only the facets a new point sees are replaced. In general position the simplices are those of a fresh triangulation (tested in 2, 3 and 4 dimensions, also for single points and for the furthest-site variant); for cospherical sets the result is one of the valid triangulations, which may differ from a fresh one's. Adding 50 points to 4000 in the plane took 19 ms against 106 ms for a fresh triangulation, and 30 ms against 149 ms for 50 to 1500 points in 3-D; what remains is rebuilding the simplex lists and barycentric transforms from the live facets.

## Exercises

1. Show that a point $q$ lies inside the circumsphere of a simplex exactly when its lift lies below the hyperplane through the simplex's lifted vertices.
2. Why does the dual of a redundant half-space fall inside the convex hull of the other dual points?
3. A Delaunay triangulation of $n$ points in the plane with $h$ of them on the hull has how many triangles?
4. Why is the convex hull of points on a sphere their spherical Delaunay triangulation?

<details>
<summary>Hints and answers</summary>

1. Subtract the hyperplane's equation from $\|x\|^2$: the difference is $\|x - c\|^2 - r^2$.
2. Its constraint is implied by the others, so moving its dual point onto their hull would not change the polytope; it can only be strictly inside.
3. $2n - h - 2$, from Euler's formula.
4. A facet's plane cuts the sphere in a small circle, and all other points lie on the far side of the plane, which is outside the circle on the sphere.

</details>

## Further reading

- C. B. Barber, D. P. Dobkin and H. Huhdanpaa, "The Quickhull algorithm for convex hulls", *ACM Transactions on Mathematical Software* 22 (1996) 469–483.
- K. Q. Brown, "Voronoi diagrams from convex hulls", *Information Processing Letters* 9 (1979) 223–228.
- H. Edelsbrunner and R. Seidel, "Voronoi diagrams and arrangements", *Discrete & Computational Geometry* 1 (1986) 25–44.
- R. J. Renka, "Algorithm 772: STRIPACK: Delaunay triangulation and Voronoi diagram on the surface of a sphere", *ACM Transactions on Mathematical Software* 23 (1997) 416–434.
- M. de Berg, O. Cheong, M. van Kreveld and M. Overmars, *Computational Geometry: Algorithms and Applications*, 3rd ed., Springer, 2008.
