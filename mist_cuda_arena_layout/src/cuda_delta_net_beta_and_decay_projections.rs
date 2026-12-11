use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_projection_weights::CudaProjectionWeights;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CudaDeltaNetBetaAndDecayProjections {
    BetaThenDecayRows {
        weight: CudaDeviceRegion,
        output_column_count: NonZeroU32,
    },
    Separate {
        beta: CudaProjectionWeights<1>,
        decay: CudaProjectionWeights<1>,
    },
}
