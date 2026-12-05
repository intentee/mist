use std::collections::BTreeSet;
use std::iter;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EndOfGenerationTokenIds {
    eos_token_id: u32,
    token_ids: BTreeSet<u32>,
}

impl EndOfGenerationTokenIds {
    #[must_use]
    pub fn new(eos_token_id: u32, further_token_ids: impl IntoIterator<Item = u32>) -> Self {
        Self {
            eos_token_id,
            token_ids: iter::once(eos_token_id).chain(further_token_ids).collect(),
        }
    }

    #[must_use]
    pub const fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    #[must_use]
    pub const fn token_ids(&self) -> &BTreeSet<u32> {
        &self.token_ids
    }
}
