use std::num::NonZeroU32;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AllowedTokenIdSet {
    pub bit_words: Vec<u32>,
}

impl AllowedTokenIdSet {
    #[must_use]
    pub fn every_token_id_below(token_id_count: NonZeroU32) -> Self {
        let token_id_count = token_id_count.get();

        Self {
            bit_words: (0..token_id_count.div_ceil(u32::BITS))
                .map(|word| {
                    let token_ids_in_word =
                        token_id_count.saturating_sub(word.saturating_mul(u32::BITS));

                    1_u32
                        .checked_shl(token_ids_in_word)
                        .map_or(u32::MAX, |bit_past_the_token_ids| {
                            bit_past_the_token_ids.wrapping_sub(1)
                        })
                })
                .collect(),
        }
    }

    #[must_use]
    pub fn contains(&self, token_id: u32) -> bool {
        self.bit_words
            .get((token_id / u32::BITS) as usize)
            .and_then(|bit_word| bit_word.checked_shr(token_id % u32::BITS))
            .is_some_and(|shifted_bit_word| shifted_bit_word & 1 == 1)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::AllowedTokenIdSet;

    #[test]
    fn every_token_id_below_the_count_is_allowed_and_none_from_it() {
        let allowed_token_ids =
            AllowedTokenIdSet::every_token_id_below(NonZeroU32::new(8).unwrap());

        assert_eq!(
            [0, 7, 8, 31].map(|token_id| allowed_token_ids.contains(token_id)),
            [true, true, false, false]
        );
    }

    #[test]
    fn token_ids_are_read_from_their_bit_in_the_word() {
        let allowed_token_ids = AllowedTokenIdSet {
            bit_words: vec![0b10, 0b1],
        };

        assert_eq!(
            [0, 1, 32, 33, 64].map(|token_id| allowed_token_ids.contains(token_id)),
            [false, true, true, false, false]
        );
    }
}
