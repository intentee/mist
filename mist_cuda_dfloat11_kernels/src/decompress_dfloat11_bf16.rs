use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_dfloat11::constants::DFLOAT11_BLOCK_THREADS;
use mist_dfloat11::constants::DFLOAT11_CODEBOOK_BYTE_COUNT;
use mist_dfloat11::constants::DFLOAT11_ELEMENTS_PER_BLOCK;

use crate::dfloat11_buffer_argument::Dfloat11BufferArgument;
use crate::dfloat11_kernels_error::Dfloat11KernelsError;

/// Launch parameters for decompressing a static `DFloat11` weight matrix into BF16 staging.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecompressDfloat11Bf16 {
    pub codebook_words: CudaDeviceRegion,
    pub sign_mantissa: CudaDeviceRegion,
    pub exponent_bitstream: CudaDeviceRegion,
    pub block_bit_offsets: CudaDeviceRegion,
    pub thread_bit_offsets: CudaDeviceRegion,
    pub element_count: NonZeroU32,
    pub output_bf16: CudaDeviceRegion,
}

impl DecompressDfloat11Bf16 {
    #[must_use]
    pub(crate) const fn block_count(&self) -> u32 {
        self.element_count
            .get()
            .div_ceil(DFLOAT11_ELEMENTS_PER_BLOCK)
    }

    pub(crate) fn validate(&self) -> Result<(), Dfloat11KernelsError> {
        let &Self {
            codebook_words,
            sign_mantissa,
            exponent_bitstream,
            block_bit_offsets,
            thread_bit_offsets,
            element_count,
            output_bf16,
        } = self;

        let blocks = self.block_count();
        let min_bitstream_bytes = size_of::<u32>().saturating_mul(2);

        [
            BufferArgumentRequiredBytes {
                argument: Dfloat11BufferArgument::CodebookWords,
                allocation: codebook_words,
                required_byte_count: Some(DFLOAT11_CODEBOOK_BYTE_COUNT),
            },
            BufferArgumentRequiredBytes {
                argument: Dfloat11BufferArgument::SignMantissa,
                allocation: sign_mantissa,
                required_byte_count: checked_region_byte_count(
                    &[element_count.get()],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Dfloat11BufferArgument::ExponentBitstream,
                allocation: exponent_bitstream,
                required_byte_count: Some(min_bitstream_bytes),
            },
            BufferArgumentRequiredBytes {
                argument: Dfloat11BufferArgument::BlockBitOffsets,
                allocation: block_bit_offsets,
                required_byte_count: checked_region_byte_count(&[blocks], size_of::<u32>()),
            },
            BufferArgumentRequiredBytes {
                argument: Dfloat11BufferArgument::ThreadBitOffsets,
                allocation: thread_bit_offsets,
                required_byte_count: checked_region_byte_count(
                    &[blocks, DFLOAT11_BLOCK_THREADS],
                    size_of::<u32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Dfloat11BufferArgument::OutputBf16,
                allocation: output_bf16,
                required_byte_count: checked_region_byte_count(
                    &[element_count.get()],
                    size_of::<u16>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Dfloat11KernelsError::BufferArgumentRejected)
    }
}
