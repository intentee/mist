use std::num::NonZeroU32;

use crate::count_expression::CountExpression;
use crate::forward_pass_counts::ForwardPassCounts;
use crate::forward_pass_round_counts::ForwardPassRoundCounts;
use crate::round_counts::RoundCounts;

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
    type RoundCounts = ForwardPassRoundCounts;

    fn resolve(self, round_counts: &ForwardPassRoundCounts) -> NonZeroU32 {
        let ForwardPassCounts {
            sequences,
            attention_query_tiles,
            attention_key_split_thread_blocks_per_token,
            delta_rule_chunks,
            convolution_token_chunks,
            ..
        } = round_counts.counts();

        match self {
            Self::AttentionKeySplitThreadBlocksPerToken => {
                attention_key_split_thread_blocks_per_token
            }
            Self::AttentionQueryTiles => attention_query_tiles,
            Self::ConvolutionTokenChunks => convolution_token_chunks,
            Self::DeltaRuleChunks => delta_rule_chunks,
            Self::Fixed(count) => count,
            Self::Sequences => sequences,
            Self::TokensMultipliedBy(multiplier) => round_counts.tokens_multiplied_by(multiplier),
        }
    }
}
