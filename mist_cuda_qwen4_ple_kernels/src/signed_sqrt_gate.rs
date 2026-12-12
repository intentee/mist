use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::qwen4_ple_buffer_argument::Qwen4PleBufferArgument;
use crate::qwen4_ple_kernels_error::Qwen4PleKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SignedSqrtGate {
    pub normed_keys: CudaDeviceRegion,
    pub normed_queries: CudaDeviceRegion,
    pub value_rows: CudaDeviceRegion,
    pub stream_count: NonZeroU32,
    pub hidden_size: NonZeroU32,
    pub token_count: NonZeroU32,
    pub gated_value_output: CudaDeviceRegion,
}

impl SignedSqrtGate {
    pub(crate) fn validate(&self) -> Result<u32, Qwen4PleKernelsError> {
        let &Self {
            normed_keys,
            normed_queries,
            value_rows,
            stream_count,
            hidden_size,
            token_count,
            gated_value_output,
        } = self;

        let total_pairs = token_count
            .get()
            .checked_mul(stream_count.get())
            .ok_or(Qwen4PleKernelsError::GridCountOverflow)?;
        let stream_bytes = checked_region_byte_count(
            &[token_count.get(), stream_count.get(), hidden_size.get()],
            size_of::<u16>(),
        );
        let value_bytes =
            checked_region_byte_count(&[token_count.get(), hidden_size.get()], size_of::<u16>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::SignedSqrtGateNormedKeys,
                allocation: normed_keys,
                required_byte_count: stream_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::SignedSqrtGateNormedQueries,
                allocation: normed_queries,
                required_byte_count: stream_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::SignedSqrtGateValueRows,
                allocation: value_rows,
                required_byte_count: value_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4PleBufferArgument::SignedSqrtGateOutputRows,
                allocation: gated_value_output,
                required_byte_count: stream_bytes,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4PleKernelsError::BufferArgumentRejected)
        .map(|()| total_pairs)
    }
}
