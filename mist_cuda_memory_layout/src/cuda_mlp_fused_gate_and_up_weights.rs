use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_nvfp4_weight_rows::CudaNvfp4WeightRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaMlpFusedGateAndUpWeights {
    Bf16 {
        weight: CudaDeviceRegion,
    },
    Nvfp4 {
        rows: CudaNvfp4WeightRows,
        input_global_scale: CudaDeviceRegion,
        accumulator_scales: CudaDeviceRegion,
    },
}
