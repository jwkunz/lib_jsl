//! A small row-major dense matrix used internally by the algorithms (contiguous storage and
//! unchecked-shape indexing keep the inner loops fast), with conversions to and from ndarray.

use crate::error::{LinalgError, Result};
use crate::scalar::Scalar;
use ndarray::{Array1, Array2, ArrayBase, Data, Ix1, Ix2};

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Mat<T> {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<T>,
}

impl<T: Scalar> Mat<T> {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Mat { rows, cols, data: vec![T::zero(); rows * cols] }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = T::one();
        }
        m
    }

    #[inline(always)]
    pub fn at(&self, i: usize, j: usize) -> T {
        self.data[i * self.cols + j]
    }

    #[inline(always)]
    pub fn at_mut(&mut self, i: usize, j: usize) -> &mut T {
        &mut self.data[i * self.cols + j]
    }

    pub fn from_array<S: Data<Elem = T>>(a: &ArrayBase<S, Ix2>) -> Result<Self> {
        let (rows, cols) = a.dim();
        let data: Vec<T> = a.iter().copied().collect();
        if data.iter().any(|v| !v.is_finite()) {
            return Err(LinalgError::NonFinite);
        }
        Ok(Mat { rows, cols, data })
    }

    pub fn into_array(self) -> Array2<T> {
        Array2::from_shape_vec((self.rows, self.cols), self.data).expect("consistent shape")
    }

    /// The conjugate transpose.
    pub fn adjoint(&self) -> Self {
        let mut t = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                t.data[j * self.rows + i] = self.at(i, j).conj();
            }
        }
        t
    }
}


/// The block size of the blocked factorisations: large enough for the matrix-multiply kernel to
/// run efficiently, small enough for the unblocked panel work to stay in cache.
pub(crate) const BLOCK: usize = 32;

/// `C ← C − A B` for row-major blocks (`A` is `m × k`, `B` is `k × n`, `C` is `m × n`), each given
/// by a pointer to its first element and its row stride.
///
/// # Safety
/// The blocks must lie inside live allocations, and `C` must not overlap `A` or `B`. They may lie
/// in the same buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sub_matmul<T: Scalar>(m: usize, k: usize, n: usize, a: *const T, lda: usize, b: *const T, ldb: usize, c: *mut T, ldc: usize) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    unsafe { T::gemm_sub(m, k, n, a, lda as isize, 1, b, ldb as isize, 1, c, ldc as isize, 1) }
}

/// `Σ x_i conj(y_i)` with four independent accumulators, so the additions pipeline.
#[inline(always)]
fn dot_conj_body<T: Scalar>(x: &[T], y: &[T]) -> T {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &y[..n]);
    let mut acc = [T::zero(); 4];
    let chunks = n / 4;
    for c in 0..chunks {
        let (xs, ys) = (&x[4 * c..4 * c + 4], &y[4 * c..4 * c + 4]);
        for l in 0..4 {
            acc[l] += xs[l] * ys[l].conj();
        }
    }
    let mut tail = T::zero();
    for i in 4 * chunks..n {
        tail += x[i] * y[i].conj();
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3]) + tail
}

/// `y ← y − a x`.
#[inline(always)]
fn axpy_sub_body<T: Scalar>(y: &mut [T], a: T, x: &[T]) {
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi -= a * xi;
    }
}

// The two level-1 kernels above, compiled a second time with AVX2 enabled and chosen at run time
// where the processor has it. AVX2 only widens the vectors (no fused multiply-add is enabled), so
// the results are bit for bit those of the portable versions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_conj_avx2<T: Scalar>(x: &[T], y: &[T]) -> T {
    dot_conj_body(x, y)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_sub_avx2<T: Scalar>(y: &mut [T], a: T, x: &[T]) {
    axpy_sub_body(y, a, x)
}

/// `Σ x_i conj(y_i)`.
#[inline]
pub(crate) fn dot_conj<T: Scalar>(x: &[T], y: &[T]) -> T {
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor supports AVX2.
        return unsafe { dot_conj_avx2(x, y) };
    }
    dot_conj_body(x, y)
}

/// `y ← y − a x`.
#[inline]
pub(crate) fn axpy_sub<T: Scalar>(y: &mut [T], a: T, x: &[T]) {
    #[cfg(target_arch = "x86_64")]
    if y.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor supports AVX2.
        return unsafe { axpy_sub_avx2(y, a, x) };
    }
    axpy_sub_body(y, a, x)
}

pub(crate) fn require_square(rows: usize, cols: usize) -> Result<()> {
    if rows != cols {
        return Err(LinalgError::NotSquare { rows, cols });
    }
    Ok(())
}

pub(crate) fn vector<T: Scalar, S: Data<Elem = T>>(b: &ArrayBase<S, Ix1>) -> Result<Vec<T>> {
    let v: Vec<T> = b.iter().copied().collect();
    if v.iter().any(|x| !x.is_finite()) {
        return Err(LinalgError::NonFinite);
    }
    Ok(v)
}

pub(crate) fn to_array1<T: Scalar>(v: Vec<T>) -> Array1<T> {
    Array1::from_vec(v)
}

/// `A B` for row-major matrices.
pub(crate) fn matmul<T: Scalar>(a: &Mat<T>, b: &Mat<T>) -> Mat<T> {
    debug_assert_eq!(a.cols, b.rows);
    let mut c = Mat::zeros(a.rows, b.cols);
    if a.rows > 0 && b.cols > 0 && a.cols > 0 {
        // SAFETY: three distinct buffers of the stated shapes; C ← 0 − A B, negated below.
        unsafe { sub_matmul(a.rows, a.cols, b.cols, a.data.as_ptr(), a.cols, b.data.as_ptr(), b.cols, c.data.as_mut_ptr(), b.cols) };
        c.data.iter_mut().for_each(|v| *v = -*v);
    }
    c
}

/// `α A + β B` for matrices of the same shape.
pub(crate) fn lincomb<T: Scalar>(alpha: T, a: &Mat<T>, beta: T, b: &Mat<T>) -> Mat<T> {
    debug_assert_eq!((a.rows, a.cols), (b.rows, b.cols));
    Mat { rows: a.rows, cols: a.cols, data: a.data.iter().zip(&b.data).map(|(&x, &y)| alpha * x + beta * y).collect() }
}

/// The 1-norm: the largest column sum of absolute values.
pub(crate) fn norm1<T: Scalar>(a: &Mat<T>) -> f64 {
    (0..a.cols).map(|j| (0..a.rows).map(|i| a.at(i, j).abs()).sum::<f64>()).fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex;

    #[test]
    fn dispatched_kernels_match_the_portable_ones_bit_for_bit() {
        let mut state = 17u64;
        let mut rnd = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        for n in [0usize, 1, 7, 8, 9, 31, 100, 257] {
            let x: Vec<f64> = (0..n).map(|_| rnd()).collect();
            let y: Vec<f64> = (0..n).map(|_| rnd()).collect();
            assert_eq!(dot_conj(&x, &y).to_bits(), dot_conj_body(&x, &y).to_bits());
            let (mut a, mut b) = (y.clone(), y.clone());
            axpy_sub(&mut a, 0.37, &x);
            axpy_sub_body(&mut b, 0.37, &x);
            assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()));
            let xc: Vec<Complex<f64>> = (0..n).map(|_| Complex::new(rnd(), rnd())).collect();
            let yc: Vec<Complex<f64>> = (0..n).map(|_| Complex::new(rnd(), rnd())).collect();
            let (d1, d2) = (dot_conj(&xc, &yc), dot_conj_body(&xc, &yc));
            assert_eq!((d1.re.to_bits(), d1.im.to_bits()), (d2.re.to_bits(), d2.im.to_bits()));
        }
    }
}
