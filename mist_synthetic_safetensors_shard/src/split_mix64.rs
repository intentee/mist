#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub const fn next_byte(&mut self) -> u8 {
        let [byte, ..] = self.next_u64().to_le_bytes();

        byte
    }

    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);

        let mixed = (self.state ^ (self.state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);

        mixed ^ (mixed >> 31)
    }

    pub const fn next_uniform_f32_between_minus_one_and_one(&mut self) -> f32 {
        let [first, second, third, fourth, ..] = self.next_u64().to_be_bytes();
        let mantissa = u32::from_be_bytes([first, second, third, fourth]) >> 9;

        f32::from_bits(0x3f80_0000 | mantissa).mul_add(2.0, -3.0)
    }
}

#[cfg(test)]
mod tests {
    use super::SplitMix64;

    #[test]
    fn seed_zero_produces_the_published_first_output() {
        assert_eq!(SplitMix64::new(0).next_u64(), 0xe220_a839_7b1d_cdaf);
    }

    #[test]
    fn uniform_values_stay_between_minus_one_and_one() {
        let mut generator = SplitMix64::new(7);

        assert!(
            (0..10_000)
                .map(|_| generator.next_uniform_f32_between_minus_one_and_one())
                .all(|value| (-1.0..1.0).contains(&value))
        );
    }
}
