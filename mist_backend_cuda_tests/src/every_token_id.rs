use std::num::NonZeroU32;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;

#[must_use]
pub fn every_token_id(embedding_row_count: NonZeroU32) -> AllowedTokenIdSet {
    AllowedTokenIdSet {
        bit_words: (0..embedding_row_count.get().div_ceil(u32::BITS))
            .map(|_| u32::MAX)
            .collect(),
    }
}
