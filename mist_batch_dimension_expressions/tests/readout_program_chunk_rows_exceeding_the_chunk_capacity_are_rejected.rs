use std::num::NonZeroU32;

use mist_batch_dimension_expressions::batch_dimension::BatchDimension;
use mist_batch_dimension_expressions::batch_dimension_expressions_error::BatchDimensionExpressionsError;
use mist_batch_dimension_expressions::counts::Counts;
use mist_batch_dimension_expressions::readout_program_counts::ReadoutProgramCounts;

#[test]
fn readout_program_chunk_rows_exceeding_the_chunk_capacity_are_rejected() {
    assert!(matches!(
        ReadoutProgramCounts {
            chunk_rows: NonZeroU32::new(5).unwrap(),
        }
        .ensure_within(ReadoutProgramCounts {
            chunk_rows: NonZeroU32::new(4).unwrap(),
        }),
        Err(BatchDimensionExpressionsError::CountAboveCapacity {
            dimension: BatchDimension::ReadoutProgramChunkRows,
            ..
        })
    ));
}
