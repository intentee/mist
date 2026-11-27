use std::num::NonZeroU32;

use mist_cuda_kernels::round_count_expression::RoundCountExpression;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaNetShape {
    pub query_key_width: NonZeroU32,
    pub value_width: NonZeroU32,
    pub query_key_rows: RoundCountExpression,
    pub value_rows: RoundCountExpression,
}
