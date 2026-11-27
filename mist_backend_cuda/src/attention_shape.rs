use std::num::NonZeroU32;

use mist_cuda_kernels::round_count_expression::RoundCountExpression;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionShape {
    pub query_width: NonZeroU32,
    pub key_value_width: NonZeroU32,
    pub query_rows: RoundCountExpression,
    pub key_value_rows: RoundCountExpression,
    pub query_elements: RoundCountExpression,
    pub rotated_pair_count: NonZeroU32,
}
