//! SplitMix64 pseudo-random generator, exactly as specified in
//! `branchopt.design.toml` under `[benchmark.gap].generator`.

/// SplitMix64 with the 64-bit state carried in `state`.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Create a generator from an explicit state.
    pub fn new(state: u64) -> Self {
        Self { state }
    }

    /// Create the generator for instance `id`: the state starts at
    /// `seed XOR (id * 0xD1B54A32D192ED03)` and the first `next()` value is
    /// consumed, so the instance's first draw is the generator's second output.
    pub fn for_instance(seed: u64, id: u64) -> Self {
        let state = seed ^ id.wrapping_mul(0xD1B5_4A32_D192_ED03);
        let mut rng = Self::new(state);
        let _ = rng.next_u64(); // the design starts the instance after one draw
        rng
    }

    /// One SplitMix64 output (state advances by the golden-ratio increment).
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform integer in `{0, ..., k-1}` via `next() mod k`.
    pub fn below(&mut self, k: u64) -> u64 {
        self.next_u64() % k
    }
}
