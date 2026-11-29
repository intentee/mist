use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_nvfp4_weight_rows::CudaNvfp4WeightRows;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaNvfp4ProjectionWeights<const PIECE_COUNT: usize> {
    pub pieces: [CudaNvfp4WeightRows; PIECE_COUNT],
    pub input_global_scale: CudaDeviceRegion,
    pub accumulator_scale: CudaDeviceRegion,
}
