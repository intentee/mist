use std::array;

/// Philox4x32-10 of Salmon et al., "Parallel random numbers: as easy as 1, 2, 3" (SC 2011), as Random123 implements it: 10 rounds, the multipliers `0xD2511F53` and `0xCD9E8D57`, and the key increments `0x9E3779B9` and `0xBB67AE85`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Philox4x32_10 {
    round_keys: [[u32; 2]; 10],
}

impl Philox4x32_10 {
    #[must_use]
    pub fn new(key: [u32; 2]) -> Self {
        let mut round_key = key;

        Self {
            round_keys: array::from_fn(|_| {
                let current_round_key = round_key;

                round_key = Self::bump(round_key);

                current_round_key
            }),
        }
    }

    #[must_use]
    pub fn block(self, counter: [u32; 4]) -> [u32; 4] {
        self.round_keys.into_iter().fold(counter, Self::round)
    }

    const fn bump([low, high]: [u32; 2]) -> [u32; 2] {
        [
            low.wrapping_add(0x9e37_79b9),
            high.wrapping_add(0xbb67_ae85),
        ]
    }

    fn multiply_high_low(multiplier: u32, value: u32) -> [u32; 2] {
        let product = u64::from(multiplier).wrapping_mul(u64::from(value));
        let [first, second, third, fourth, fifth, sixth, seventh, eighth] = product.to_be_bytes();

        [
            u32::from_be_bytes([first, second, third, fourth]),
            u32::from_be_bytes([fifth, sixth, seventh, eighth]),
        ]
    }

    fn round([first, second, third, fourth]: [u32; 4], [low_key, high_key]: [u32; 2]) -> [u32; 4] {
        let [first_high, first_low] = Self::multiply_high_low(0xd251_1f53, first);
        let [third_high, third_low] = Self::multiply_high_low(0xcd9e_8d57, third);

        [
            third_high ^ second ^ low_key,
            third_low,
            first_high ^ fourth ^ high_key,
            first_low,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::Philox4x32_10;

    #[test]
    fn blocks_match_the_random123_known_answers() {
        assert_eq!(
            [
                Philox4x32_10::new([0, 0]).block([0, 0, 0, 0]),
                Philox4x32_10::new([u32::MAX, u32::MAX]).block([u32::MAX; 4]),
                Philox4x32_10::new([0xa409_3822, 0x299f_31d0]).block([
                    0x243f_6a88,
                    0x85a3_08d3,
                    0x1319_8a2e,
                    0x0370_7344
                ]),
            ],
            [
                [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8],
                [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd],
                [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1],
            ]
        );
    }
}
