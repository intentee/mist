use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_nvfp4_rows::CudaNvfp4Rows;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaNvfp4ProjectionWeights<const PIECE_COUNT: usize> {
    pub pieces: [CudaNvfp4Rows; PIECE_COUNT],
    pub global_scale: CudaDeviceRegion,
}
