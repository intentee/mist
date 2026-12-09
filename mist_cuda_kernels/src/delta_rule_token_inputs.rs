use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleTokenInputs<TCount = NonZeroU32> {
    pub queries: CudaDeviceRegion,
    pub keys: CudaDeviceRegion,
    pub values: TokenRowColumns,
    pub token_gates: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub token_count: TCount,
}

impl<TCount: CountExpression> DeltaRuleTokenInputs<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> DeltaRuleTokenInputs {
        let Self {
            queries,
            keys,
            values,
            token_gates,
            token_positions,
            token_count,
        } = self;

        DeltaRuleTokenInputs {
            queries,
            keys,
            values,
            token_gates,
            token_positions,
            token_count: token_count.resolve(counts),
        }
    }
}

impl<TCount> WithoutBuffers for DeltaRuleTokenInputs<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            queries: self.queries.without_buffers(),
            keys: self.keys.without_buffers(),
            values: self.values.without_buffers(),
            token_gates: self.token_gates.without_buffers(),
            token_positions: self.token_positions.without_buffers(),
            ..self
        }
    }
}
