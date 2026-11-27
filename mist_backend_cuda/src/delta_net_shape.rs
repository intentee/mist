use std::num::NonZeroU32;

use mist_cuda_kernels::per_round_count_expression::PerRoundCountExpression;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaNetShape {
    pub query_key_width: NonZeroU32,
    pub value_width: NonZeroU32,
    pub query_key_rows: PerRoundCountExpression,
    pub value_rows: PerRoundCountExpression,
}
