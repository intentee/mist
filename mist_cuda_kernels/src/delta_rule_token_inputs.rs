use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::count_expression::CountExpression;

#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleTokenInputs<TCount = NonZeroU32> {
    pub queries: CudaDeviceRegion,
    pub keys: CudaDeviceRegion,
    pub values: CudaDeviceRegion,
    pub token_gates: CudaDeviceRegion,
    pub token_count: TCount,
}

impl<TCount: CountExpression> DeltaRuleTokenInputs<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> DeltaRuleTokenInputs {
        let Self {
            queries,
            keys,
            values,
            token_gates,
            token_count,
        } = self;

        DeltaRuleTokenInputs {
            queries,
            keys,
            values,
            token_gates,
            token_count: token_count.resolve(counts),
        }
    }
}
