use std::num::NonZeroU32;

use crate::count_expression::CountExpression;
use crate::forward_pass_counts::ForwardPassCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ForwardPassCountExpression {
    AttentionKeySplitThreadBlocksPerToken,
    AttentionQueryTiles,
    ConvolutionTokenChunks,
    DeltaRuleChunks,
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
            delta_rule_chunks,
            convolution_token_chunks,
        }: ForwardPassCounts,
    ) -> NonZeroU32 {
        match self {
            Self::AttentionKeySplitThreadBlocksPerToken => {
                attention_key_split_thread_blocks_per_token
            }
            Self::AttentionQueryTiles => attention_query_tiles,
            Self::ConvolutionTokenChunks => convolution_token_chunks,
            Self::DeltaRuleChunks => delta_rule_chunks,
            Self::Fixed(count) => count,
            Self::Sequences => sequences,
            Self::TokensMultipliedBy(multiple) => tokens.saturating_mul(multiple),
        }
    }
}
