use std::num::NonZeroU32;

use mist_batch_dimension_expressions::batch_dimension::BatchDimension;
use mist_batch_dimension_expressions::batch_dimension_expressions_error::BatchDimensionExpressionsError;
use mist_batch_dimension_expressions::counts::Counts;
use mist_batch_dimension_expressions::forward_pass_counts::ForwardPassCounts;

#[test]
fn forward_pass_attention_key_split_thread_blocks_per_token_exceeding_the_step_capacity_are_rejected()
 {
    let counts_with_key_splits = |key_split_count: u32| ForwardPassCounts {
        tokens: NonZeroU32::new(4).unwrap(),
        sequences: NonZeroU32::new(2).unwrap(),
        attention_query_tiles: NonZeroU32::new(2).unwrap(),
        attention_key_split_thread_blocks_per_token: NonZeroU32::new(key_split_count).unwrap(),
        delta_rule_chunks: NonZeroU32::MIN,
        convolution_token_chunks: NonZeroU32::MIN,
    };

    assert!(matches!(
        counts_with_key_splits(3).ensure_within(counts_with_key_splits(2)),
        Err(BatchDimensionExpressionsError::CountAboveCapacity {
            dimension: BatchDimension::ForwardPassAttentionKeySplitThreadBlocksPerToken,
            ..
        })
    ));
}
