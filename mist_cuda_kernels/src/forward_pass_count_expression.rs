use std::num::NonZeroU32;

use crate::count_expression::CountExpression;
use crate::forward_pass_counts::ForwardPassCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ForwardPassCountExpression {
    AttentionKeySplitThreadBlocksPerToken,
    AttentionQueryTiles,
    Fixed(NonZeroU32),
    Sequences,
    TokensMultipliedBy(NonZeroU32),
}

impl CountExpression for ForwardPassCountExpression {
    type Counts = ForwardPassCounts;

    fn resolve(
        self,
        ForwardPassCounts {
            tokens,
            sequences,
            attention_query_tiles,
            attention_key_split_thread_blocks_per_token,
        }: ForwardPassCounts,
    ) -> NonZeroU32 {
        match self {
            Self::AttentionKeySplitThreadBlocksPerToken => {
                attention_key_split_thread_blocks_per_token
            }
            Self::AttentionQueryTiles => attention_query_tiles,
            Self::Fixed(count) => count,
            Self::Sequences => sequences,
            Self::TokensMultipliedBy(multiple) => tokens.saturating_mul(multiple),
        }
    }
}
