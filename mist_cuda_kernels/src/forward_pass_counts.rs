use std::num::NonZeroU32;

use crate::counts::Counts;
use crate::cuda_kernels_error::CudaKernelsError;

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
    ) -> Result<(), CudaKernelsError> {
        let Self {
            tokens: token_count,
            sequences: sequence_count,
            attention_query_tiles: attention_query_tile_count,
            attention_key_split_thread_blocks_per_token,
            delta_rule_chunks: delta_rule_chunk_count,
            convolution_token_chunks: convolution_token_chunk_count,
        } = self;

        if token_count > token_capacity {
            Err(CudaKernelsError::ForwardPassTokensExceedStepCapacity {
                token_count,
                token_capacity,
            })
        } else if sequence_count > sequence_capacity {
            Err(CudaKernelsError::ForwardPassSequencesExceedStepCapacity {
                sequence_count,
                sequence_capacity,
            })
        } else if attention_query_tile_count > attention_query_tile_capacity {
            Err(
                CudaKernelsError::ForwardPassAttentionQueryTilesExceedStepCapacity {
                    attention_query_tile_count,
                    attention_query_tile_capacity,
                },
            )
        } else if attention_key_split_thread_blocks_per_token
            > attention_key_split_thread_blocks_per_token_capacity
        {
            Err(
                CudaKernelsError::ForwardPassAttentionKeySplitThreadBlocksPerTokenExceedStepCapacity {
                    attention_key_split_thread_blocks_per_token,
                    attention_key_split_thread_blocks_per_token_capacity,
                },
            )
        } else if delta_rule_chunk_count > delta_rule_chunk_capacity {
            Err(
                CudaKernelsError::ForwardPassDeltaRuleChunksExceedStepCapacity {
                    delta_rule_chunk_count,
                    delta_rule_chunk_capacity,
                },
            )
        } else if convolution_token_chunk_count > convolution_token_chunk_capacity {
            Err(
                CudaKernelsError::ForwardPassConvolutionTokenChunksExceedStepCapacity {
                    convolution_token_chunk_count,
                    convolution_token_chunk_capacity,
                },
            )
        } else {
            Ok(())
        }
    }
}
