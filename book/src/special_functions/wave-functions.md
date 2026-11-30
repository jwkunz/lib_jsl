# Mathieu, parabolic cylinder and spheroidal wave functions

<div class="entry-summary">

| | |
|---|---|
| **Problem** | Evaluate the functions that separate the wave and heat equations in elliptic, parabolic and spheroidal coordinates: Mathieu functions and their characteristic values, parabolic cylinder functions, and spheroidal wave functions |
| **Devised by** | Émile Mathieu (1868), vibrations of an elliptic membrane; Heinrich Weber (1869), parabolic cylinder functions; Josef Meixner and Carson Flammer (1950s), spheroidal wave functions; Shanjie Zhang and Jianming Jin (1996), the algorithms in SciPy |
| **Accuracy** | Characteristic values to $10^{-15}$; Mathieu and spheroidal functions to $10^{-11}$; $D_v$ to $10^{-14}$ against 50-digit references, where SciPy's errs by up to $10^{-1}$; spheroidal radial functions of the second kind satisfy their Wronskian to $10^{-10}$ or better, where SciPy's fail it by up to $10^{2}$ |
| **Cost** | One tridiagonal eigenproblem of size about $m/2 + 30 + 4\sqrt q$ per characteristic value, then a series of that length |
| **Read first** | [Bessel functions](bessel.md), [Hypergeometric functions](hypergeometric.md) |
| **API** | [`mathieu`](../../api/lib_jsl_special_functions/mathieu/index.html) (`mathieu_a`, `mathieu_b`, `mathieu_cem`, `mathieu_sem`, `mathieu_modcem1`, `mathieu_modcem2`, `mathieu_modsem1`, `mathieu_modsem2`); [`parabolic_cylinder`](../../api/lib_jsl_special_functions/parabolic_cylinder/index.html) (`pbdv`, `pbvv`, `pbwa`); [`spheroidal`](../../api/lib_jsl_special_functions/spheroidal/index.html) (`pro_cv`, `obl_cv`, `pro_ang1`, `obl_ang1`, `pro_rad1`, `obl_rad1`, `pro_rad2`, `obl_rad2`) |

</div>

## Overview

Separating the Helmholtz equation $\nabla^2 u + k^2 u = 0$ in Cartesian, cylindrical and spherical coordinates gives trigonometric, Bessel and Legendre functions. Three other coordinate systems give the functions of this entry.

- **Elliptic cylinder coordinates** give Mathieu's equation $y'' + (a - 2q\cos 2x)y = 0$. Its periodic solutions $\mathrm{ce}_m$, $\mathrm{se}_m$ exist only for characteristic values $a_m(q)$, $b_m(q)$. Its modified form $y'' - (a - 2q\cosh 2z)y = 0$ gives the radial functions $\mathrm{Mc}^{(j)}_m$, $\mathrm{Ms}^{(j)}_m$.

  The same equation governs a pendulum with a vibrating support, ions in a Paul trap, and waves in periodic media; the characteristic values chart its stable and unstable regions.
- **Parabolic cylinder coordinates** give Weber's equation $y'' - (x^2/4 + a)y = 0$, with solutions $U(a, x) = D_{-a-1/2}(x)$ and $V(a, x)$, and $y'' + (x^2/4 - a)y = 0$, with solutions $W(a, \pm x)$. These are also the quantum harmonic oscillator, barrier tunnelling, and uniform asymptotics near turning points.
- **Prolate and oblate spheroidal coordinates** give $(1 - x^2)y'' - 2xy' + (\lambda - c^2x^2 - m^2/(1-x^2))y = 0$. Its angular solutions $S_{mn}(c, x)$ exist for characteristic values $\lambda_{mn}(c)$, and come with radial solutions $R_{mn}(c, \xi)$. They describe scattering by elongated bodies and antennas, and give the Slepian functions of time-frequency analysis.

## Where it is used

These functions separate wave and heat equations in unusual coordinates.

- **Mathieu functions.** Vibrations of an elliptical drum, waves in elliptical waveguides, and the stability of an ion in a quadrupole trap (the Paul trap used in mass spectrometers).
- **Parabolic cylinder functions.** Quantum tunnelling through a barrier, the Landau-Zener transition and the inverted oscillator.
- **Spheroidal wave functions.** Prolate spheroidal functions give the signals most concentrated in both time and frequency, used in the design of windows and in the study of band-limited signals.

## History

Mathieu met his equation in 1868 while studying the vibrations of an elliptic drum. Weber met the parabolic cylinder functions a year later, and Niven the spheroidal ones in 1880. Their theory was systematised by McLachlan (1947) for Mathieu functions, and by Meixner and Schäfke (1954) and Flammer (1957) for spheroidal functions. Computing them well remained awkward until Zhang and Jin's *Computation of Special Functions* (1996), whose Fortran routines SciPy wraps.

## The idea

### Characteristic values as eigenvalues

Substituting $\mathrm{ce}_{2n}(x) = \sum_k A_{2k}\cos 2kx$ into Mathieu's equation gives a three-term recurrence. The families $\mathrm{ce}_{2n}$, $\mathrm{ce}_{2n+1}$, $\mathrm{se}_{2n+1}$, $\mathrm{se}_{2n+2}$ each give one, for example
$$(4 - a)A_2 + q(2A_0 + A_4) = 0,\qquad (4k^2 - a)A_{2k} + q(A_{2k-2} + A_{2k+2}) = 0.$$
Truncated, each recurrence is a tridiagonal matrix whose eigenvalues are the characteristic values in increasing order, and whose eigenvectors are the Fourier coefficients. The off-diagonal products are positive, so the matrix is similar to a symmetric one: the implicit QL method gives the eigenvalues and inverse iteration the eigenvectors.

The spheroidal functions work the same way. Expanding $S_{mn}(c, x) = \sum' d_r P^m_{m+r}(x)$ in associated Legendre functions gives Flammer's three-term recurrence for the $d_r$. Its eigenvalues are $\lambda_{mn}(c)$; in the oblate case $c^2$ is replaced by $-c^2$.

![Mathieu characteristic values a_m(q) and b_m(q)](../generated/special_functions/mathieu_chart.svg)

<p class="caption" id="fig-6-20"><strong>Figure 6.20.</strong> Mathieu characteristic values against q. At q = 0 they are m²; as q grows, aₘ and bₘ₊₁ merge in pairs, and between the curves lie the bands of the Mathieu equation's unstable solutions.</p>

### Radial functions as Bessel series

The modified Mathieu functions are series of products of Bessel functions (DLMF 28.24). With $u_1 = \sqrt q\,e^{-z}$ and $u_2 = \sqrt q\,e^{z}$,
$$\mathrm{Mc}^{(j)}_{2n}(z, q) = \sum_k (-1)^{k+n}\frac{A_{2k}}{A_{2s}}\frac{J_{k-s}(u_1)\,\mathcal C_{k+s}(u_2) + J_{k+s}(u_1)\,\mathcal C_{k-s}(u_2)}{\varepsilon_s},$$
with $\mathcal C = J$ or $Y$ for the first and second kinds. The pivot $s$ is chosen at the largest coefficient to avoid cancellation. The spheroidal radial functions of the first kind are likewise series of spherical Bessel functions $j_{m+r}(c\xi)$ with weights $(2m+r)!/r!\,d_r$.

### Parabolic cylinder functions without cancellation

Near the origin, $D_v$ and $V_v$ are combinations of an even and an odd series. For large $x$, however, $D_v(x)$ decays like $e^{-x^2/4}$ while both series grow like $e^{x^2/4}$, so their combination loses about $x^2/(2\ln 10)$ digits: seven at $x = 5.8$, which is where Zhang and Jin switch to asymptotics. The library avoids the cancellation:
- **$D_v$ for $x \ge 0$:** from the integral (DLMF 12.5.1)
  $$D_v(x) = \frac{e^{-x^2/4}}{\Gamma(-v)}\int_0^\infty t^{-v-1}e^{-t^2/2 - xt}\,dt \qquad (v < 0),$$
  evaluated by the exp-sinh quadrature rule, and for $v \ge 0$ by the recurrence $D_{v+1} = xD_v - vD_{v-1}$ upward from two such values.
- **$V_v$:** grows, so its series are safe; an asymptotic series takes over for $x \ge 8$.
- **Negative $x$:** connection formulas written with $1/\Gamma$, so that integer orders are not special cases.

### Radial functions of the second kind

The radial functions of the first kind are regular at $\xi = 1$ (prolate) or $\xi = 0$ (oblate), and are series of spherical Bessel functions $j_{m+r}(c\xi)$. The second solution of the radial equation $(\xi^2 - s)R'' + 2\xi R' - \bigl(\lambda - c^2\xi^2 + s\,m^2/(\xi^2 - s)\bigr)R = 0$, with $s = 1$ for prolate and $-1$ for oblate, is $R^{(2)}$ with $R^{(2)} \sim y_n(c\xi)$ as $\xi \to \infty$ (Flammer's normalisation, as $R^{(1)} \sim j_n(c\xi)$). The outgoing combination $R^{(3)} = R^{(1)} + iR^{(2)}$ behaves like the spherical Hankel function $h_n^{(1)}(c\xi)$, and has an asymptotic series in $1/\xi$. Substituting $R^{(3)} = e^{ic\xi}\sum_k a_k\xi^{-k-1}$ into the equation, multiplied by $(\xi^2 - s)$ to make its coefficients polynomial, gives a five-term recurrence:
$$2ic\,j\,a_j = \bigl(sc^2 - \lambda + j(j-1)\bigr)a_{j-1} + 2ics(2j-3)\,a_{j-2} + s\bigl(\lambda - sc^2 - m^2 - 2(j-2)^2\bigr)a_{j-3} - 2ic(j-3)\,a_{j-4} + (j-4)(j-3)\,a_{j-5},$$
started from $a_0 = (-i)^{n+1}/c$. The series diverges, but its terms first shrink: the library sums it up to the smallest term, which needs $2c\xi$ somewhat above $\lambda$ and is of the order of $e^{-2c\xi}$ relative to the sum: about $10^{-26}$ at $c\xi = 30$. The imaginary part of the sum and of its derivative are $R^{(2)}$ and $R^{(2)\prime}$ at that point, and the equation is integrated inward from there to the wanted $\xi$ (Dormand and Prince's 5(4) pair, relative tolerance $10^{-13}$). Inward, the second-kind solution is the dominant one: it grows like $(\xi - 1)^{-m/2}$ (like $\ln(\xi - 1)$ for $m = 0$) as the singular point is approached, so an error in the regular component cannot spoil it. The real part of the same sum is the first-kind function, since $R^{(1)}$ has no $y_n$ component at infinity; this is how the construction was checked against the series of the first kind.

The two solutions satisfy a Wronskian identity, $R^{(1)}R^{(2)\prime} - R^{(1)\prime}R^{(2)} = 1/\bigl(c(\xi^2 - s)\bigr)$, which makes an independent test of any implementation.

### Normalisations

SciPy's conventions are followed throughout:
- **Mathieu:** $\int_0^{2\pi}\mathrm{ce}_m^2 = \pi$ with $\mathrm{ce}_m(0, q) > 0$ and $\mathrm{se}_m'(0, q) > 0$ (DLMF 28.2.30). Angles are in degrees, but derivatives are taken with respect to radians.
- **Spheroidal angular functions:** Flammer's normalisation, $S_{mn}(c, 0) = P^m_n(0)$, or $S'_{mn}(c, 0) = P^{m\prime}_n(0)$ when $n - m$ is odd. The associated Legendre functions are taken without the Condon-Shortley phase.

## Implementation

```rust,ignore
{{#include ../../../crates/special_functions/src/mathieu.rs:mathieu_matrix}}
```

```rust,ignore
{{#include ../../../crates/special_functions/src/mathieu.rs:modified}}
```

```rust,ignore
{{#include ../../../crates/special_functions/src/parabolic_cylinder.rs:pbdv}}
```

```rust,ignore
{{#include ../../../crates/special_functions/src/spheroidal.rs:flammer}}
```

```rust,ignore
{{#include ../../../crates/special_functions/src/spheroidal.rs:radial2}}
```

- Characteristic values come from the symmetric form of each matrix. The coefficient vectors come from inverse iteration on the original, non-symmetric matrix.
- `pro_rad2` and `obl_rad2` start the integration at $\xi_0 = \max(\xi, 30/c, |\lambda|/c)$ (doubled until the series converges), so their cost grows with $|\lambda|/c$ and, for very small $c$, with $1/c$. Measured in release mode at $\xi = 1.5$ (prolate) and $0.5$ (oblate): 0.5 ms for $n \le 5$ at $c = 1$, 8 ms at $n = 20$, 30 ms at $n = 40$ and 64 ms at $n = 60$; $c = 0.01$ with $n = 10$ takes 2.7 ms. That is fast enough that no second algorithm was added. The oblate functions are finite at $\xi = 0$, and so is the library's `obl_rad1`, which there returns the limit of the series (only the $r = 0$ term contributes to the value and only $r = 1$ to the derivative).

## In practice

The references are from SciPy 1.17.1, written by `book/generator/data/make_wave220_refs.py`. For the parabolic cylinder functions, both the library and SciPy are compared with 50-digit values from mpmath:

<p class="caption" id="tab-6-15"><strong>Table 6.15.</strong> Mathieu, parabolic cylinder and spheroidal wave functions against SciPy (and mpmath).</p>

{{#include ../generated/special_functions/wave220.md}}

- **Mathieu and spheroidal functions** agree with SciPy to about $10^{-11}$ or better: the same eigenproblems and series, solved independently.
- **$D_v$ is more accurate than SciPy's.** Where SciPy's power series loses digits to cancellation, with errors up to $10^{-1}$ in these cases, the integral representation keeps them.
- **$W(a, x)$** is computed by power series in both libraries. Near the turning point $x^2/4 = a$ both lose a few digits to cancellation.

**Large $q$.** The modified Mathieu functions of the first and second kind have the Wronskian $\mathrm{Mc}^{(1)}\mathrm{Mc}^{(2)\prime} - \mathrm{Mc}^{(1)\prime}\mathrm{Mc}^{(2)} = 2/\pi$ for every order, argument and $q$, and the same for $\mathrm{Ms}$. An error in either function's coefficients, or a leak of the first kind into the second, changes it, and there is no other reference at these $q$ (SciPy's routines are not reliable there). The worst deviation over $m \in \{0, 1, 2, 5, 10\}$, $z \in \{0.2, 1\}$ and the cosine and sine families:

<p class="caption" id="tab-6-16"><strong>Table 6.16.</strong> Wronskian of the modified Mathieu functions at large q.</p>

{{#include ../generated/special_functions/wave227_mathieu.md}}

**Spheroidal radial functions of the second kind.** Each case is checked against SciPy's and by the Wronskian identity, whose relative residual measures the error of $R^{(2)}$ and its derivative with the library's $R^{(1)}$:

<p class="caption" id="tab-6-17"><strong>Table 6.17.</strong> `pro_rad2` and `obl_rad2` against SciPy, and the Wronskian residual of each.</p>

{{#include ../generated/special_functions/wave227.md}}

Where SciPy's values are accurate the two agree to $10^{-10}$ or better, and the library's Wronskian residual is $2 \times 10^{-13}$ to $5 \times 10^{-11}$ throughout. SciPy's own residuals show where its routine fails: up to $5 \times 10^{-4}$ for the larger orders near $\xi = 1$, an $R^{(2)}$ of the wrong sign and size for $m = 3$, $n = 3$, $c = 8$, and denormal numbers in place of the oblate values in half of the oblate cases (including $m = 0$, $n = 0$, $c = 1$). The comparison with SciPy is therefore a check only where SciPy is right.

**Strengths**

- One method, a tridiagonal eigenproblem plus a series, for all the characteristic values and periodic functions, with no tabulated starting guesses.
- $D_v$ accurate for large arguments, where SciPy's is not.
- SciPy's conventions throughout, including degrees for the Mathieu argument.

**Weaknesses**

- Large $q$ or $c$ need large matrices and long series. The modified Mathieu functions stay accurate to $10^{-14}$ (by the Wronskian test below) up to $q = 10^4$. Beyond that, and for large $z$ earlier, the product series needs Bessel functions of order up to about $8\sqrt q$ at the small argument $\sqrt q\,e^{-z}$, which underflow, while those at the large argument overflow, so the products are $0 \cdot \infty$. Since 2.40 the functions fall back, where the direct evaluation is not finite, to a scaled one that holds every Bessel function as a sign and a logarithm (Miller's backward recurrence for $J$, the forward recurrence for $Y$, both rescaled), and the products are formed as $e^{\ln a + \ln b}$. It agrees with the direct one to $10^{-9}$ where both are finite, and keeps the Wronskian at $2/\pi$ to $10^{-7}$ at $q = 2.5 \times 10^4$ and $10^5$ (the tests' limit; the cost is the eigenproblem and the tables, which grow with $\sqrt q$).
- `pbwa` goes beyond SciPy's range $|a|, |x| \le 5$ (inside it the series is unchanged). Outside it, `W(a, x)` is carried from $x = 0$ by Taylor steps of length at most $\min(1, 2/\sqrt{|a - c^2/4|})$, which is stable in the oscillatory region and for the growing solution (Wronskian residual $10^{-14}$ for $|x|$ up to 50 and $a$ from $-20$ to $10$; values equal to mpmath's to $10^{-12}$ at $(0, 30)$ and $(-10, 20)$). For $a > 0$, $x > 0$ the solution *decays* through the barrier $x < 2\sqrt a$ and an integration from 0 would lose $e^{2\int\sqrt{a - t^2/4}\,dt}$ of its accuracy, so there it is computed from the integral representation of the complex parabolic cylinder function (DLMF 12.14.4, 12.5.1), with an exp-sinh rule: $4.66239\ldots \times 10^{-7}$ for $W(10, 5)$ to $5 \times 10^{-8}$ (the stepped value was wrong in the third digit), and $W(20, 10)$ to the right sign and size where the stepped value was $-2$. Values this small are determined by cancellation in a real part and carry a few digits less than the oscillatory ones.
- No Mathieu functions of complex argument.

## Exercises

1. Show that for $q = 0$ the matrix of the $\mathrm{ce}_{2n}$ family is diagonal with entries $(2k)^2$, so that $a_{2n}(0) = 4n^2$.
2. Why are $a_{2n+1}(-q) = b_{2n+1}(q)$?
3. Derive the recurrence $D_{v+1}(x) = xD_v(x) - vD_{v-1}(x)$ from the integral representation.
4. Why does the series for $D_v(x)$ lose about $x^2/(2\ln 10)$ digits?
5. Derive the Wronskian $R^{(1)}R^{(2)\prime} - R^{(1)\prime}R^{(2)} = 1/(c(\xi^2 - s))$ from the radial equation, and find the constant from the large-$\xi$ behaviour.
6. Why is the inward integration of the second-kind function stable, and the outward integration of the first-kind function not?

<details>
<summary>Hints and answers</summary>

1. Every off-diagonal entry is a multiple of $q$.
2. Replacing $x$ by $\pi/2 - x$ changes the sign of $\cos 2x$ and turns $\cos(2k+1)x$ into $\pm\sin(2k+1)x$.
3. Integrate $\frac{d}{dt}\bigl(t^{-v}e^{-t^2/2 - xt}\bigr)$ from 0 to ∞.
4. The two series grow like $e^{x^2/4}$ and the result decays like $e^{-x^2/4}$, a ratio of $e^{x^2/2}$.
5. Write the equation as $\bigl((\xi^2 - s)R'\bigr)' = q(\xi)R$. For two solutions, $\bigl((\xi^2 - s)(R_1R_2' - R_1'R_2)\bigr)' = 0$, so $(\xi^2 - s)W$ is constant. With $R_1 \sim \cos\theta/(c\xi)$ and $R_2 \sim \sin\theta/(c\xi)$, $\theta = c\xi - (n+1)\pi/2$, the leading part of $W$ is $c(\cos^2\theta + \sin^2\theta)/(c\xi)^2 = 1/(c\xi^2)$, so the constant is $1/c$.
6. Toward the singular point $\xi = 1$ the second solution grows (like $(\xi - 1)^{-m/2}$) while the first stays bounded, so an error in the mix of the two is dwarfed by the growth of the one wanted. Outward, the first-kind solution is the smaller of the two near the singular point, and an error of rounding size in the second-kind component grows relative to it until it dominates.

</details>

## Further reading

- S. Zhang and J. Jin, *Computation of Special Functions*, Wiley, 1996, chapters 13–15.
- C. Flammer, *Spheroidal Wave Functions*, Stanford University Press, 1957.
- N. W. McLachlan, *Theory and Application of Mathieu Functions*, Oxford, 1947.
- NIST *Digital Library of Mathematical Functions*, chapters 12, 28 and 30 (dlmf.nist.gov).
- J. Meixner and F. W. Schäfke, *Mathieusche Funktionen und Sphäroidfunktionen*, Springer, 1954.
