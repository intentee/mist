use std::num::NonZeroU32;

use mist_cuda_kernels::per_round_count_expression::PerRoundCountExpression;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionShape {
    pub query_width: NonZeroU32,
    pub key_value_width: NonZeroU32,
    pub query_rows: PerRoundCountExpression,
    pub key_value_rows: PerRoundCountExpression,
    pub query_elements: PerRoundCountExpression,
    pub rotated_pair_count: NonZeroU32,
}
