use std::num::NonZeroU32;

use thiserror::Error;

use crate::batch_dimension::BatchDimension;

#[derive(Debug, Error)]
pub enum BatchDimensionExpressionsError {
    #[error(
        "the round's {dimension:?} count of {count} is above the capacity of {capacity} its launches were validated at"
    )]
    CountAboveCapacity {
        dimension: BatchDimension,
        count: NonZeroU32,
        capacity: NonZeroU32,
    },
}
