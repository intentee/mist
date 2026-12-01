use mist_decoder_layout::fp8_e4m3_projection_weights::Fp8E4m3ProjectionWeights;

use crate::row_range::RowRange;

pub struct Fp8E4m3WeightRowRanges<'weights> {
    pub weights: &'weights Fp8E4m3ProjectionWeights,
    pub row_ranges: Vec<RowRange>,
}
