use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::qwen4_hyper_connection_buffer_argument::Qwen4HyperConnectionBufferArgument;
use crate::qwen4_hyper_connection_kernels_error::Qwen4HyperConnectionKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpandHyperStreams {
    pub input_rows: CudaDeviceRegion,
    pub stream_count: NonZeroU32,
    pub hidden_size: NonZeroU32,
    pub token_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl ExpandHyperStreams {
    pub(crate) fn validate(&self) -> Result<(), Qwen4HyperConnectionKernelsError> {
        let &Self {
            input_rows,
            stream_count,
            hidden_size,
            token_count,
            output_rows,
        } = self;

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::ExpandInputRows,
                allocation: input_rows,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), hidden_size.get()],
                    size_of::<u16>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::ExpandOutputRows,
                allocation: output_rows,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), stream_count.get(), hidden_size.get()],
                    size_of::<u16>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4HyperConnectionKernelsError::BufferArgumentRejected)
    }
}
