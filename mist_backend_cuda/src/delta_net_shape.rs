use std::num::NonZeroU32;

use mist_cuda_kernels::forward_pass_count_expression::ForwardPassCountExpression;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaNetShape {
    pub query_key_width: NonZeroU32,
    pub value_width: NonZeroU32,
    pub query_key_rows: ForwardPassCountExpression,
    pub value_rows: ForwardPassCountExpression,
}
