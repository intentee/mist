use std::num::NonZeroU32;

use mist_batch_dimension_expressions::forward_pass_count_expression::ForwardPassCountExpression;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionShape {
    pub query_width: NonZeroU32,
    pub key_value_width: NonZeroU32,
    pub query_rows: ForwardPassCountExpression,
    pub key_value_rows: ForwardPassCountExpression,
    pub query_elements: ForwardPassCountExpression,
    pub rotated_pair_count: NonZeroU32,
}
