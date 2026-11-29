use std::num::NonZeroU32;

use mist_split_mix64::split_mix64::SplitMix64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SeededPrompts {
    pub seed: u64,
    pub token_id_exclusive_upper_bound: NonZeroU32,
    pub prompt_token_count: NonZeroU32,
}

impl SeededPrompts {
    #[must_use]
    pub(crate) fn prompt_token_ids(self, prompt_index: u32) -> Vec<u32> {
        let mut generator = SplitMix64::new(self.seed.wrapping_add(u64::from(prompt_index)));

        (0..self.prompt_token_count.get())
            .map(|_| {
                let [first, second, third, fourth, ..] = generator.next_u64().to_le_bytes();

                u32::from_le_bytes([first, second, third, fourth])
                    % self.token_id_exclusive_upper_bound
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::SeededPrompts;

    fn prompts() -> SeededPrompts {
        SeededPrompts {
            seed: 3,
            token_id_exclusive_upper_bound: NonZeroU32::new(1_000).unwrap(),
            prompt_token_count: NonZeroU32::new(64).unwrap(),
        }
    }

    #[test]
    fn prompts_of_distinct_indices_differ() {
        assert_ne!(prompts().prompt_token_ids(0), prompts().prompt_token_ids(1));
    }

    #[test]
    fn prompt_token_ids_stay_below_the_token_id_limit() {
        assert!(
            prompts()
                .prompt_token_ids(5)
                .iter()
                .all(|&token_id| token_id < 1_000)
        );
    }
}
