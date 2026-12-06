use crate::token_row_columns::TokenRowColumns;
use crate::without_buffers::WithoutBuffers;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleTokenGateInputs {
    pub decay_inputs: TokenRowColumns,
    pub beta_inputs: TokenRowColumns,
}

impl WithoutBuffers for DeltaRuleTokenGateInputs {
    fn without_buffers(self) -> Self {
        Self {
            decay_inputs: self.decay_inputs.without_buffers(),
            beta_inputs: self.beta_inputs.without_buffers(),
        }
    }
}
