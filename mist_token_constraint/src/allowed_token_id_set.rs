#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AllowedTokenIdSet {
    pub bit_words: Vec<u32>,
}

impl AllowedTokenIdSet {
    #[must_use]
    pub fn contains(&self, token_id: u32) -> bool {
        self.bit_words
            .get(token_id as usize / 32)
            .and_then(|bit_word| bit_word.checked_shr(token_id % 32))
            .is_some_and(|shifted_bit_word| shifted_bit_word & 1 == 1)
    }
}

#[cfg(test)]
mod tests {
    use super::AllowedTokenIdSet;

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
