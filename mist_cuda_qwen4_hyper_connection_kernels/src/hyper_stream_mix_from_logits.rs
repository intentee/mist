use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::qwen4_hyper_connection_buffer_argument::Qwen4HyperConnectionBufferArgument;
use crate::qwen4_hyper_connection_kernels_error::Qwen4HyperConnectionKernelsError;

/// Launch parameters for mixing per-channel hyper-stream logits (`[token_count, stream_count, hidden_size]`)
/// against `normed_streams` into `[token_count, hidden_size]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HyperStreamMixFromLogits {
    pub mix_logits: CudaDeviceRegion,
    pub normed_streams: CudaDeviceRegion,
    pub stream_count: NonZeroU32,
    pub hidden_size: NonZeroU32,
    pub token_count: NonZeroU32,
    pub mixed_output: CudaDeviceRegion,
}

impl HyperStreamMixFromLogits {
    pub(crate) fn validate(&self) -> Result<(), Qwen4HyperConnectionKernelsError> {
        let &Self {
            mix_logits,
            normed_streams,
            stream_count,
            hidden_size,
            token_count,
            mixed_output,
        } = self;

        let streams_bytes = checked_region_byte_count(
            &[token_count.get(), stream_count.get(), hidden_size.get()],
            size_of::<u16>(),
        );
        let output_bytes =
            checked_region_byte_count(&[token_count.get(), hidden_size.get()], size_of::<u16>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::StreamMixFromLogitsInputLogits,
                allocation: mix_logits,
                required_byte_count: streams_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::StreamMixFromLogitsNormedStreams,
                allocation: normed_streams,
                required_byte_count: streams_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::StreamMixFromLogitsOutputRows,
                allocation: mixed_output,
                required_byte_count: output_bytes,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4HyperConnectionKernelsError::BufferArgumentRejected)
    }
}
