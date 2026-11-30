# Real and multidimensional FFTs

<div class="entry-summary">

| | |
|---|---|
| **Problem** | Compute the DFT of real data, returning only the non-redundant half of the spectrum; compute DFTs of two-, three- and $d$-dimensional arrays |
| **Devised by** | The two-for-one and half-length tricks: James Cooley, Peter Lewis and Peter Welch (1970); real-data FFTs: Henrik Sorensen, Douglas Jones, Michael Heideman and C. Sidney Burrus (1987); multidimensional transforms by separability: classical |
| **Accuracy** | $O(\varepsilon\log n)$, as the underlying complex FFT |
| **Cost** | Real FFT: one complex FFT of length $n/2$ plus $O(n)$ work. $d$-dimensional: $O(N\log N)$ for $N$ points in all |
| **Read first** | [The fast Fourier transform](fft.md) |
| **API** | [`RealFft`](../../api/lib_jsl_ffts/real_fft/struct.RealFft.html), [`rfft`](../../api/lib_jsl_ffts/real_fft/fn.rfft.html), [`irfft`](../../api/lib_jsl_ffts/real_fft/fn.irfft.html), [`fft2`](../../api/lib_jsl_ffts/multidimensional_fft/fn.fft2.html), [`ifft2`](../../api/lib_jsl_ffts/multidimensional_fft/fn.ifft2.html), [`fft3`](../../api/lib_jsl_ffts/multidimensional_fft/fn.fft3.html), [`fftn`](../../api/lib_jsl_ffts/multidimensional_fft/fn.fftn.html), [`fft_axis`](../../api/lib_jsl_ffts/multidimensional_fft/fn.fft_axis.html), [`fftshift`](../../api/lib_jsl_ffts/multidimensional_fft/fn.fftshift.html), [`fftfreq`](../../api/lib_jsl_ffts/helpers/fn.fftfreq.html), [`rfftfreq`](../../api/lib_jsl_ffts/helpers/fn.rfftfreq.html), [`next_fast_len`](../../api/lib_jsl_ffts/helpers/fn.next_fast_len.html), [`rfftn`](../../api/lib_jsl_ffts/helpers/fn.rfftn.html), [`irfftn`](../../api/lib_jsl_ffts/helpers/fn.irfftn.html), [`dctn`](../../api/lib_jsl_ffts/helpers/fn.dctn.html), [`dstn`](../../api/lib_jsl_ffts/helpers/fn.dstn.html) |

</div>

## Overview

Most measured signals are real, and the DFT of a real signal is **conjugate symmetric**: $X_{n-k} = \overline{X_k}$. Half the spectrum is
redundant, and a complex FFT of real data wastes half its work on zero imaginary parts. A **real FFT** packs the $n$ real samples into
$n/2$ complex numbers, transforms those, and untangles the result: about half the arithmetic, returning the $n/2 + 1$ independent bins.

Images, volumes and fields are multidimensional, and the multidimensional DFT is **separable**: it is the composition of
one-dimensional DFTs along each axis. A two-dimensional transform of an image is a transform of every row followed by a transform
of every column.

## Where it is used

Most real data are real-valued and many are arrays, not vectors.

- **Images.** Two-dimensional FFTs underlie image filtering, deblurring, registration of photographs and phase correlation to align frames.
- **Volumes and fields.** 3-D FFTs are used in MRI, in seismic processing and in turbulence and weather simulations, where spectral methods solve PDEs on periodic boxes.
- **Real signals.** The real FFT halves memory and time for audio, sensor and measurement data, which is the common case.

## History

James Cooley, Peter Lewis and Peter Welch (1970) described the standard ways to exploit real data: transforming two real signals
with one complex FFT, and transforming one real signal of length $n$ with a complex FFT of length $n/2$. Henrik Sorensen, Douglas Jones,
Michael Heideman and C. Sidney Burrus (1987) developed dedicated real-valued FFT algorithms. Multidimensional FFTs by rows and columns
are as old as the FFT itself; the row-column method's poor use of cache for large arrays later motivated transposition and
vector-radix algorithms.

## The idea

### The real FFT by half-length packing

**Half the spectrum is redundant.** If the samples $x_m$ are real, taking the complex conjugate
of the DFT sum only changes the sign of the exponent, which is the same as replacing $k$ by
$n - k$. So $X_{n-k} = \overline{X_k}$: the upper half of the spectrum is the mirror image of the
lower half, conjugated. Only the bins $k = 0, \ldots, n/2$ carry information, and a transform
that takes $n$ real numbers in and gives $n/2 + 1$ complex numbers out should be able to do about
half the work.

**The packing trick.** For even $n = 2m$, one way to achieve this is to let a complex FFT of half
the length carry two real sequences at once, one in its real part and one in its imaginary part.
Pack the even- and odd-indexed samples as

$$
z_j = x_{2j} + i\,x_{2j+1}, \qquad j = 0, \ldots, m - 1,
$$

and compute the complex DFT $Z$ of length $m$. Let $E$ and $O$ be the DFTs of the even and odd
samples separately. The DFT is linear, so $Z_k = E_k + iO_k$. That is one complex equation for two
complex unknowns, but a second comes from the symmetry just described. $E$ and $O$ are DFTs of
*real* sequences, so $\overline{E_{m-k}} = E_k$ and $\overline{O_{m-k}} = O_k$, and therefore

$$
\overline{Z_{m-k}} = \overline{E_{m-k}} - i\,\overline{O_{m-k}} = E_k - iO_k .
$$

Adding and subtracting the two equations separates the transforms:

$$
E_k = \tfrac12\big(Z_k + \overline{Z_{m-k}}\big), \qquad O_k = \tfrac1{2i}\big(Z_k - \overline{Z_{m-k}}\big) .
$$

Finally $E$ and $O$ are exactly the two half-length transforms of the
[radix-2 FFT](fft.md#the-radix-2-cooley-tukey-algorithm), so one more butterfly step combines
them into the spectrum of the original signal:

$$
X_k = E_k + e^{-2\pi ik/n}O_k, \qquad k = 0, \ldots, m .
$$

The inverse transform reverses these steps. Odd lengths cannot be packed this way and use a
complex transform of the full length.

**What it buys in practice.** The arithmetic is about halved, but the packing and untangling are
extra $O(n)$ passes over memory, which the fast vectorised FFT does not hide. On this machine:

<p class="caption" id="tab-8-3"><strong>Table 8.3.</strong> Time of the real FFT against a complex FFT of real data.</p>

{{#include ../generated/fft/real_fft.md}}

`RealFft` takes 14% to 32% less time than a complex FFT of the real data from about four thousand points up, with the saving growing
with length. For short signals it is about one and a half times *slower*: the transform itself is so cheap there that the $O(n)$ packing
and untangling passes dominate. The untangling loop must be written with care: taking two integer remainders per bin to handle the
wrap-around at $k = 0$ and $k = m$ makes `RealFft` 1.6 to 2.1 times *slower* than the complex FFT it is meant to replace. The library
handles those two bins separately and computes the bins $k$ and $m - k$ together.

### Multidimensional transforms

The DFT of a $d$-dimensional array, such as an image ($d = 2$) or a volume ($d = 3$), has one
frequency index per axis:

$$
X_{k_1\cdots k_d} = \sum_{m_1}\cdots\sum_{m_d}x_{m_1\cdots m_d}\,e^{-2\pi i(k_1m_1/n_1 + \cdots + k_dm_d/n_d)} .
$$

The exponential of a sum is a product of exponentials, one per axis. In two dimensions, for
example,

$$
X_{k_1k_2} = \sum_{m_1}e^{-2\pi ik_1m_1/n_1}\Big(\sum_{m_2}x_{m_1m_2}\,e^{-2\pi ik_2m_2/n_2}\Big) .
$$

The inner sum is a one-dimensional DFT of row $m_1$; the outer sum is then a one-dimensional DFT
down each column of the result. So no new algorithm is needed: transform every line parallel to
axis 1, then every line parallel to axis 2, and so on. The cost is $O(N\log N)$ for
$N = n_1\cdots n_d$ points.

Each output is the amplitude of a plane wave, a sinusoid with $k_1$ cycles along the first axis
and $k_2$ along the second. A real plane wave in the data transforms to a pair of peaks, at
$(k_1, k_2)$ and its mirror image. `fftshift` moves the zero frequency from the corner of the
array to its centre for display, as is conventional for images.

### Helpers: frequencies, fast lengths and N-D transforms

A few small functions, following `scipy.fft`, make spectra easier to use.

- **Frequencies of the bins.** Bin $k$ of an $n$-point DFT of samples spaced $d$ apart is the frequency $k/(nd)$. Bins above $n/2$ are
  the negative frequencies $(k - n)/(nd)$. `fftfreq(n, d)` lists them in the order the FFT returns them,
  $[0, 1, \ldots, \lceil n/2\rceil - 1, -\lfloor n/2\rfloor, \ldots, -1]/(nd)$, and `rfftfreq` lists the $\lfloor n/2\rfloor + 1$
  non-negative ones of a real FFT. `ifftshift` undoes `fftshift`; the two differ for odd lengths.
- **Fast lengths.** The FFT is fastest when $n$ has only small prime factors. Bluestein's algorithm handles any length, at about three
  times the cost. Padding a signal to `next_fast_len(n)` is usually much cheaper: the next length whose factors are 2, 3 and 5 (for real
  data, matching SciPy) or also 7 and 11 (for complex data). It is found by a depth-first search over the products of prime powers. For example,
  1021 is prime, and `next_fast_len(1021)` is $1024 = 2^{10}$.
- **N-dimensional real transforms.** `rfftn` applies a real FFT along the last axis, keeping $\lfloor n/2\rfloor + 1$ bins, and complex
  FFTs along the others. It returns the non-redundant half of `fftn`. `irfftn` inverts it, given the output shape, since a last axis of
  length $n$ or $n + 1$ gives the same number of bins when $n$ is even.
- **N-dimensional DCTs and DSTs.** The cosine and sine transforms are separable too, so `dctn` and `dstn` apply the one-dimensional
  transforms of the [DCT entry](dct.md) along every axis in turn. The 2-D DCT-II is the transform of JPEG blocks.

## Algorithm

**`RealFft::forward`**, for a real input of even length $n = 2m$.

1. **Pack.** Form the complex sequence $z_j = x_{2j} + ix_{2j+1}$ for $j = 0, \ldots, m - 1$.
2. **Transform** $z$ with a complex FFT of length $m$.
3. **The two unpaired bins.** $E_0$ and $O_0$ are the real and imaginary parts of $Z_0$, so
   $X_0 = E_0 + O_0$ and $X_m = E_0 - O_0$, both real.
4. **Untangle the rest in pairs.** For each $k$ from 1 to $m/2$, compute $E_k$ and $O_k$ from
   $Z_k$ and $\overline{Z_{m-k}}$, and set $X_k = E_k + e^{-2\pi ik/n}O_k$. The same two values
   $Z_k$ and $Z_{m-k}$ also give bin $m - k$, so both are produced in one pass of the loop.

The output is the $m + 1$ bins $X_0, \ldots, X_m$. The inverse runs the steps backwards. An odd
length is transformed by a complex FFT of the full length, of which the first $(n + 1)/2$ bins
are returned.

**`fftn`**, for an array with $d$ axes. For each axis in turn:

1. plan a one-dimensional `Fft` for the length of that axis;
2. for every line of the array parallel to the axis, copy the line into a buffer, transform
   it, and copy it back.

A line along the last axis is contiguous in memory; a line along another axis is read with a
stride, which is why it is copied to a buffer first.

## Implementation

```rust,ignore
{{#include ../../../crates/ffts/src/real_fft.rs:real_forward}}
```

```rust,ignore
{{#include ../../../crates/ffts/src/multidimensional_fft.rs:fft_axis}}
```

```rust,ignore
{{#include ../../../crates/ffts/src/helpers.rs:next_fast_len}}
```

```rust,ignore
{{#include ../../../crates/ffts/src/helpers.rs:rfftn}}
```

- `RealFft::forward` is unscaled; `RealFft::inverse` divides by $n$, so the pair round-trips exactly.
- The multidimensional transforms work on `ndarray` arrays of complex numbers and accept any lengths along each axis.

## In practice

```rust,ignore
{{#include ../../../crates/ffts/examples/fft_real_and_2d.rs}}
```

The helpers are compared with SciPy 1.17.1 (references from `book/generator/data/make_utilities_refs.py`):

<p class="caption" id="tab-8-4"><strong>Table 8.4.</strong> The FFT helpers against SciPy.</p>

{{#include ../generated/fft/helpers_scipy.md}}

**Strengths**

- Real transforms return only the non-redundant half spectrum and save time for long signals.
- Any number of dimensions and any lengths, through one-dimensional engines.

**Weaknesses**

- The real FFT's $O(n)$ passes limit its gain to between about a seventh and a third of the time at the lengths measured, and turn it into a loss for short signals; a dedicated real-data algorithm would do better.
- The row-column method copies every line; transposition-based or vector-radix algorithms make better use of cache for large arrays.

## Exercises

1. Prove that the DFT of a real sequence is conjugate symmetric.
2. Derive $E_k$ and $O_k$ from $Z$ and verify the untangling formula for $n = 4$.
3. Use one complex FFT to transform two real signals at once, and separate the results.
4. Show that the two-dimensional DFT of a separable array $x_{ij} = a_ib_j$ is the outer product of the one-dimensional DFTs.
5. Compute the 2D power spectrum of an image with a periodic stripe pattern and locate the stripe frequency.
6. Why is `next_fast_len(97, real = false)` equal to 98 but `next_fast_len(97, real = true)` equal to 100?

<details>
<summary>Hints and answers</summary>

1. For real $x$, $X_{n-k} = \sum x_je^{-2\pi ij(n-k)/n} = \sum x_je^{2\pi ijk/n} = \overline{X_k}$.
2. With $z_j = x_{2j} + ix_{2j+1}$ and $Z = \mathrm{DFT}_m(z)$, $E_k = (Z_k + \overline{Z_{m-k}})/2$ and $O_k = (Z_k - \overline{Z_{m-k}})/(2i)$ are the transforms of the even and odd samples, and $X_k = E_k + e^{-2\pi ik/n}O_k$. For $n = 4$ ($m = 2$) check each $X_k$ directly.
3. Form $z = x + iy$ and transform; then $X_k = (Z_k + \overline{Z_{n-k}})/2$ and $Y_k = (Z_k - \overline{Z_{n-k}})/(2i)$.
4. $X_{kl} = \sum_i\sum_ja_ib_je^{-2\pi i(ik/m + jl/n)} = \big(\sum_ia_ie^{-2\pi iik/m}\big)\big(\sum_jb_je^{-2\pi ijl/n}\big)$.
5. A stripe pattern is a sinusoid along one direction, so its power spectrum has two symmetric peaks at $\pm$ the stripe frequency; read the position of the peak off the bin indices and convert with the image size.
6. $98 = 2 \cdot 7^2$ is allowed when 7 is a permitted factor (complex transforms); with factors 2, 3 and 5 only, the next candidates are $98$ (no), $99 = 3^2 \cdot 11$ (no) and $100 = 2^2 5^2$.

</details>

## Further reading

- J. W. Cooley, P. A. W. Lewis and P. D. Welch, "The fast Fourier transform algorithm: programming considerations in the calculation of
  sine, cosine and Laplace transforms", *Journal of Sound and Vibration* 12 (1970) 315–337.
- H. V. Sorensen, D. L. Jones, M. T. Heideman and C. S. Burrus, "Real-valued fast Fourier transform algorithms", *IEEE Transactions on
  Acoustics, Speech, and Signal Processing* 35 (1987) 849–863.
- W. H. Press et al., *Numerical Recipes*, 3rd ed., Cambridge University Press, 2007, §12.3–12.5.
