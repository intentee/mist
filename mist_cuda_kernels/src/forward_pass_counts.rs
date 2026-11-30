use std::num::NonZeroU32;

use crate::counts::Counts;
use crate::cuda_kernels_error::CudaKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ForwardPassCounts {
    pub tokens: NonZeroU32,
    pub sequences: NonZeroU32,
    pub attention_query_tiles: NonZeroU32,
    pub attention_key_split_thread_blocks_per_token: NonZeroU32,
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
        }: Self,
    ) -> Result<(), CudaKernelsError> {
        let Self {
            tokens: token_count,
            sequences: sequence_count,
            attention_query_tiles: attention_query_tile_count,
            attention_key_split_thread_blocks_per_token,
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
        } else {
            Ok(())
        }
    }
}
