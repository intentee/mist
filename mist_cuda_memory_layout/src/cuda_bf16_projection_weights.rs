use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_projection_adaptation::CudaProjectionAdaptation;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaBf16ProjectionWeights<const PIECE_COUNT: usize> {
    pub pieces: [CudaDeviceRegion; PIECE_COUNT],
    pub adaptation: CudaProjectionAdaptation<PIECE_COUNT>,
}
