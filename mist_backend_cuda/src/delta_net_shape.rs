use mist_cuda_kernels::forward_pass_count_expression::ForwardPassCountExpression;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaNetShape {
    pub token_value_heads: ForwardPassCountExpression,
}
