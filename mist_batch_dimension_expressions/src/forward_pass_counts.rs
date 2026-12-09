use std::num::NonZeroU32;

use crate::batch_dimension::BatchDimension;
use crate::batch_dimension_count::BatchDimensionCount;
use crate::batch_dimension_expressions_error::BatchDimensionExpressionsError;
use crate::counts::Counts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ForwardPassCounts {
    pub tokens: NonZeroU32,
    pub sequences: NonZeroU32,
    pub attention_query_tiles: NonZeroU32,
    pub attention_key_split_thread_blocks_per_token: NonZeroU32,
    pub delta_rule_chunks: NonZeroU32,
    pub convolution_token_chunks: NonZeroU32,
}

impl Counts for ForwardPassCounts {
    fn ensure_within(
        self,
        Self {
            tokens: token_capacity,
            sequences: sequence_capacity,
            attention_query_tiles: attention_query_tile_capacity,
            attention_key_split_thread_blocks_per_token:
                attention_key_split_thread_blocks_per_token_capacity,
            delta_rule_chunks: delta_rule_chunk_capacity,
            convolution_token_chunks: convolution_token_chunk_capacity,
        }: Self,
    ) -> Result<(), BatchDimensionExpressionsError> {
        let Self {
            tokens: token_count,
            sequences: sequence_count,
            attention_query_tiles: attention_query_tile_count,
            attention_key_split_thread_blocks_per_token,
            delta_rule_chunks: delta_rule_chunk_count,
            convolution_token_chunks: convolution_token_chunk_count,
        } = self;

        BatchDimensionCount {
            dimension: BatchDimension::ForwardPassTokens,
            count: token_count,
            capacity: token_capacity,
        }
        .ensure_within_capacity()
        .and_then(|()| {
            BatchDimensionCount {
                dimension: BatchDimension::ForwardPassSequences,
                count: sequence_count,
                capacity: sequence_capacity,
            }
            .ensure_within_capacity()
        })
        .and_then(|()| {
            BatchDimensionCount {
                dimension: BatchDimension::ForwardPassAttentionQueryTiles,
                count: attention_query_tile_count,
                capacity: attention_query_tile_capacity,
            }
            .ensure_within_capacity()
        })
        .and_then(|()| {
            BatchDimensionCount {
                dimension: BatchDimension::ForwardPassAttentionKeySplitThreadBlocksPerToken,
                count: attention_key_split_thread_blocks_per_token,
                capacity: attention_key_split_thread_blocks_per_token_capacity,
            }
            .ensure_within_capacity()
        })
        .and_then(|()| {
            BatchDimensionCount {
                dimension: BatchDimension::ForwardPassDeltaRuleChunks,
                count: delta_rule_chunk_count,
                capacity: delta_rule_chunk_capacity,
            }
            .ensure_within_capacity()
        })
        .and_then(|()| {
            BatchDimensionCount {
                dimension: BatchDimension::ForwardPassConvolutionTokenChunks,
                count: convolution_token_chunk_count,
                capacity: convolution_token_chunk_capacity,
            }
            .ensure_within_capacity()
        })
    }
}
