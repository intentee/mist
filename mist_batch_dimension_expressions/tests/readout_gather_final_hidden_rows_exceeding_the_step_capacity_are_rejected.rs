use std::num::NonZeroU32;

use mist_batch_dimension_expressions::batch_dimension::BatchDimension;
use mist_batch_dimension_expressions::batch_dimension_expressions_error::BatchDimensionExpressionsError;
use mist_batch_dimension_expressions::counts::Counts;
use mist_batch_dimension_expressions::readout_gather_counts::ReadoutGatherCounts;

#[test]
fn readout_gather_final_hidden_rows_exceeding_the_step_capacity_are_rejected() {
    assert!(matches!(
        ReadoutGatherCounts {
            final_hidden_state_rows: NonZeroU32::new(5).unwrap(),
            readout_rows: NonZeroU32::new(2).unwrap(),
        }
        .ensure_within(ReadoutGatherCounts {
            final_hidden_state_rows: NonZeroU32::new(4).unwrap(),
            readout_rows: NonZeroU32::new(2).unwrap(),
        }),
        Err(BatchDimensionExpressionsError::CountAboveCapacity {
            dimension: BatchDimension::ReadoutGatherFinalHiddenRows,
            ..
        })
    ));
}
