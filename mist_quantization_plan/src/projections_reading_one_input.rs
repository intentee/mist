use std::num::NonZeroU32;

use crate::quantized_projection::QuantizedProjection;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProjectionsReadingOneInput {
    pub input_width: NonZeroU32,
    pub projections: Vec<QuantizedProjection>,
}
