use mist_split_mix64::split_mix64::SplitMix64;

pub trait SyntheticValueSource {
    fn next_byte(&mut self) -> u8;

    fn next_uniform_f32_from_minus_one_inclusive_to_one_exclusive(&mut self) -> f32;
}

impl SyntheticValueSource for SplitMix64 {
    fn next_byte(&mut self) -> u8 {
        let [byte, ..] = self.next_u64().to_le_bytes();

        byte
    }

    fn next_uniform_f32_from_minus_one_inclusive_to_one_exclusive(&mut self) -> f32 {
        let [first, second, third, fourth, ..] = self.next_u64().to_be_bytes();
        let mantissa = u32::from_be_bytes([first, second, third, fourth]) >> 9;

        f32::from_bits(0x3f80_0000 | mantissa).mul_add(2.0, -3.0)
    }
}

#[cfg(test)]
mod tests {
    use mist_split_mix64::split_mix64::SplitMix64;

    use super::SyntheticValueSource;

    #[test]
    fn uniform_values_stay_from_minus_one_inclusive_to_one_exclusive() {
        let mut generator = SplitMix64::new(7);

        assert!(
            (0..10_000)
                .map(|_| generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive())
                .all(|value| (-1.0..1.0).contains(&value))
        );
    }
}
