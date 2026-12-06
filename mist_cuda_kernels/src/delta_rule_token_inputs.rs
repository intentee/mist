use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::count_expression::CountExpression;
use crate::token_row_columns::TokenRowColumns;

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
