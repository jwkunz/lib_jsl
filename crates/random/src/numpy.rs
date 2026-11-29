//! NumPy's default random generator, `numpy.random.default_rng(seed)`: `SeedSequence` mixing of the
//! seed and the PCG64 generator, so that a seeded run here draws the same uniform numbers as NumPy
//! (and as SciPy functions that take `random_state=seed`).
//!
//! See the book entry [Random variate generation](https://jwkunz.github.io/lib_jsl/book/random/variate-generation.html).

use crate::uniform_generator::UniformGenerator;

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;
const POOL_SIZE: usize = 4;

fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut v = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hash_const);
    v ^ (v >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> XSHIFT)
}

/// NumPy's `SeedSequence` for an integer seed: the entropy pool, from which any number of 32-bit
/// words of state are generated.
#[derive(Clone, Debug)]
pub struct SeedSequence {
    pool: [u32; POOL_SIZE],
}

impl SeedSequence {
    /// `SeedSequence(seed)` for a non-negative integer seed.
    pub fn new(seed: u128) -> Self {
        // The entropy as little-endian 32-bit words (at least one, as NumPy gives 0 for seed 0).
        let mut words: Vec<u32> = Vec::new();
        let mut s = seed;
        while s > 0 {
            words.push((s & 0xffff_ffff) as u32);
            s >>= 32;
        }
        if words.is_empty() {
            words.push(0);
        }
        let mut pool = [0u32; POOL_SIZE];
        let mut hash_const = INIT_A;
        for (i, p) in pool.iter_mut().enumerate() {
            *p = hashmix(words.get(i).copied().unwrap_or(0), &mut hash_const);
        }
        for i_src in 0..POOL_SIZE {
            for i_dst in 0..POOL_SIZE {
                if i_src != i_dst {
                    let h = hashmix(pool[i_src], &mut hash_const);
                    pool[i_dst] = mix(pool[i_dst], h);
                }
            }
        }
        for &w in words.iter().skip(POOL_SIZE) {
            for p in pool.iter_mut() {
                let h = hashmix(w, &mut hash_const);
                *p = mix(*p, h);
            }
        }
        SeedSequence { pool }
    }

    /// `generate_state(n_words, np.uint32)`.
    pub fn generate_state_u32(&self, n_words: usize) -> Vec<u32> {
        let mut hash_const = INIT_B;
        (0..n_words)
            .map(|i| {
                let mut v = self.pool[i % POOL_SIZE] ^ hash_const;
                hash_const = hash_const.wrapping_mul(MULT_B);
                v = v.wrapping_mul(hash_const);
                v ^ (v >> XSHIFT)
            })
            .collect()
    }

    /// `generate_state(n_words, np.uint64)`: pairs of 32-bit words, the first the low half.
    pub fn generate_state_u64(&self, n_words: usize) -> Vec<u64> {
        self.generate_state_u32(2 * n_words).chunks_exact(2).map(|w| u64::from(w[0]) | (u64::from(w[1]) << 32)).collect()
    }
}

const PCG_MULT: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

/// NumPy's PCG64 generator (`numpy.random.PCG64`, the one behind `default_rng`): a 128-bit linear
/// congruential generator with the XSL-RR output function.
#[derive(Clone, Debug)]
pub struct Pcg64 {
    state: u128,
    inc: u128,
}

impl Pcg64 {
    /// `default_rng(seed)` / `PCG64(seed)`.
    pub fn from_seed(seed: u128) -> Self {
        Self::from_seed_sequence(&SeedSequence::new(seed))
    }

    /// `PCG64(seed_sequence)`.
    pub fn from_seed_sequence(ss: &SeedSequence) -> Self {
        let v = ss.generate_state_u64(4);
        let initstate = (u128::from(v[0]) << 64) | u128::from(v[1]);
        let initseq = (u128::from(v[2]) << 64) | u128::from(v[3]);
        let mut g = Pcg64 { state: 0, inc: (initseq << 1) | 1 };
        g.step();
        g.state = g.state.wrapping_add(initstate);
        g.step();
        g
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }
}

impl UniformGenerator for Pcg64 {
    fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        let (hi, lo) = ((s >> 64) as u64, s as u64);
        (hi ^ lo).rotate_right((s >> 122) as u32)
    }

    /// `Generator.random()`: 53 random bits, as `(u >> 11) · 2⁻⁵³`.
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values from NumPy: `default_rng(seed).random(3)` and `PCG64(seed).random_raw(2)`.
    #[test]
    fn matches_numpy_streams() {
        let draw = |seed: u128| {
            let mut g = Pcg64::from_seed(seed);
            (0..3).map(|_| g.next_f64()).collect::<Vec<f64>>()
        };
        assert_eq!(draw(0), vec![0.6369616873214543, 0.2697867137638703, 0.04097352393619469]);
        assert_eq!(draw(12345), vec![0.22733602246716966, 0.31675833970975287, 0.7973654573327341]);
        // Seeds of two and three 32-bit words.
        assert_eq!(draw((1 << 40) + 7), vec![0.829812891829413, 0.25530515834910417, 0.15379071585298754]);
        assert_eq!(draw((1 << 70) + 3), vec![0.4203871190878119, 0.2858736967365757, 0.10627311818295038]);
        let mut g = Pcg64::from_seed((1 << 40) + 7);
        assert_eq!([g.next_u64(), g.next_u64()], [15307346044642009514, 4709548916763817589]);
        let mut g = Pcg64::from_seed((1 << 70) + 3);
        assert_eq!([g.next_u64(), g.next_u64()], [7754773597696927362, 5273438921104871389]);
    }
}
