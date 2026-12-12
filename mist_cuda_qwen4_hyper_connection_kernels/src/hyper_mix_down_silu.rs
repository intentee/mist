use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::qwen4_hyper_connection_buffer_argument::Qwen4HyperConnectionBufferArgument;
use crate::qwen4_hyper_connection_kernels_error::Qwen4HyperConnectionKernelsError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HyperMixDownSilu {
    pub normed_streams: CudaDeviceRegion,
    pub mix_down_weight: CudaDeviceRegion,
    pub pre_silu_scale: f32,
    pub flattened_stream_width: NonZeroU32,
    pub low_rank: NonZeroU32,
    pub token_count: NonZeroU32,
    pub low_rank_output: CudaDeviceRegion,
}

impl HyperMixDownSilu {
    pub(crate) fn validate(&self) -> Result<(), Qwen4HyperConnectionKernelsError> {
        let &Self {
            normed_streams,
            mix_down_weight,
            flattened_stream_width,
            low_rank,
            token_count,
            low_rank_output,
            ..
        } = self;

        let input_bytes = checked_region_byte_count(
            &[token_count.get(), flattened_stream_width.get()],
            size_of::<u16>(),
        );
        let weight_bytes = checked_region_byte_count(
            &[low_rank.get(), flattened_stream_width.get()],
            size_of::<u16>(),
        );
        let output_bytes =
            checked_region_byte_count(&[token_count.get(), low_rank.get()], size_of::<u16>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::MixDownNormedStreams,
                allocation: normed_streams,
                required_byte_count: input_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::MixDownWeight,
                allocation: mix_down_weight,
                required_byte_count: weight_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::MixDownOutputRows,
                allocation: low_rank_output,
                required_byte_count: output_bytes,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4HyperConnectionKernelsError::BufferArgumentRejected)
    }
}
