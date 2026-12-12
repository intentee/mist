use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::qwen4_ple_buffer_argument::Qwen4PleBufferArgument;
use crate::qwen4_ple_kernels_error::Qwen4PleKernelsError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DequantizeFp8NgramRows {
    pub fp8_bytes: CudaDeviceRegion,
    pub weight_scale: f32,
    pub embedding_dim: NonZeroU32,
    pub token_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl DequantizeFp8NgramRows {
    pub(crate) fn validate(&self) -> Result<(), Qwen4PleKernelsError> {
        let &Self {
            fp8_bytes,
            embedding_dim,
            token_count,
            output_rows,
            ..
        } = self;

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::DequantizeFp8Bytes,
                allocation: fp8_bytes,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), embedding_dim.get()],
                    size_of::<u8>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::DequantizeOutputRows,
                allocation: output_rows,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), embedding_dim.get()],
                    size_of::<u16>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4PleKernelsError::BufferArgumentRejected)
    }
}
