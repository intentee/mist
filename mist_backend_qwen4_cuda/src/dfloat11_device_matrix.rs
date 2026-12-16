use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

#[derive(Clone, Copy, Debug)]
pub struct Dfloat11DeviceMatrix {
    pub codebook_words: CudaDeviceRegion,
    pub sign_mantissa: CudaDeviceRegion,
    pub exponent_bitstream: CudaDeviceRegion,
    pub block_bit_offsets: CudaDeviceRegion,
    pub thread_bit_offsets: CudaDeviceRegion,
    pub element_count: NonZeroU32,
    pub uncompressed_bytes: usize,
}
