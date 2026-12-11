use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CudaBf16ProjectionWeights<const PIECE_COUNT: usize> {
    pub pieces: [CudaDeviceRegion; PIECE_COUNT],
}
