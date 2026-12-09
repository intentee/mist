use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;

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
