use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaLowRankUpdate<const PIECE_COUNT: usize> {
    pub down: CudaDeviceRegion,
    pub up_pieces: [CudaDeviceRegion; PIECE_COUNT],
    pub rank: NonZeroU32,
    pub scale: f64,
}
