use std::num::NonZeroU32;

use crate::batch_dimension::BatchDimension;
use crate::batch_dimension_expressions_error::BatchDimensionExpressionsError;

pub struct BatchDimensionCount {
    pub dimension: BatchDimension,
    pub count: NonZeroU32,
    pub capacity: NonZeroU32,
}

impl BatchDimensionCount {
    pub(crate) fn ensure_within_capacity(self) -> Result<(), BatchDimensionExpressionsError> {
        let Self {
            dimension,
            count,
            capacity,
        } = self;

        (count <= capacity).then_some(()).ok_or(
            BatchDimensionExpressionsError::CountAboveCapacity {
                dimension,
                count,
                capacity,
            },
        )
    }
}
