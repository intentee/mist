use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::qwen4_hyper_connection_buffer_argument::Qwen4HyperConnectionBufferArgument;
use crate::qwen4_hyper_connection_kernels_error::Qwen4HyperConnectionKernelsError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaleThenSiluRows {
    pub input_rows: CudaDeviceRegion,
    pub scale_factor: f32,
    pub column_count: NonZeroU32,
    pub token_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl ScaleThenSiluRows {
    pub(crate) fn validate(&self) -> Result<(), Qwen4HyperConnectionKernelsError> {
        let &Self {
            input_rows,
            column_count,
            token_count,
            output_rows,
            ..
        } = self;

        let rows_bytes =
            checked_region_byte_count(&[token_count.get(), column_count.get()], size_of::<u16>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::ScaleThenSiluInputRows,
                allocation: input_rows,
                required_byte_count: rows_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::ScaleThenSiluOutputRows,
                allocation: output_rows,
                required_byte_count: rows_bytes,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4HyperConnectionKernelsError::BufferArgumentRejected)
    }
}
