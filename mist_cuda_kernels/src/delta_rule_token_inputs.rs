use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::count_expression::CountExpression;

#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleTokenInputs<TCount = NonZeroU32> {
    pub queries: CudaDeviceRegion,
    pub keys: CudaDeviceRegion,
    pub values: CudaDeviceRegion,
    pub decay_inputs: CudaDeviceRegion,
    pub beta_inputs: CudaDeviceRegion,
    pub token_count: TCount,
}

impl<TCount: CountExpression> DeltaRuleTokenInputs<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> DeltaRuleTokenInputs {
        let Self {
            queries,
            keys,
            values,
            decay_inputs,
            beta_inputs,
            token_count,
        } = self;

        DeltaRuleTokenInputs {
            queries,
            keys,
            values,
            decay_inputs,
            beta_inputs,
            token_count: token_count.resolve(counts),
        }
    }
}
