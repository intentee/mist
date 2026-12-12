use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::qwen4_hyper_connection_buffer_argument::Qwen4HyperConnectionBufferArgument;
use crate::qwen4_hyper_connection_kernels_error::Qwen4HyperConnectionKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HyperStreamInject {
    pub input_streams: CudaDeviceRegion,
    pub normed_streams: CudaDeviceRegion,
    pub block_inject_weight: CudaDeviceRegion,
    pub block_output: CudaDeviceRegion,
    pub stream_count: NonZeroU32,
    pub hidden_size: NonZeroU32,
    pub token_count: NonZeroU32,
    pub output_streams: CudaDeviceRegion,
}

impl HyperStreamInject {
    pub(crate) fn validate(&self) -> Result<(), Qwen4HyperConnectionKernelsError> {
        let &Self {
            input_streams,
            normed_streams,
            block_inject_weight,
            block_output,
            stream_count,
            hidden_size,
            token_count,
            output_streams,
        } = self;

        let streams_bytes = checked_region_byte_count(
            &[token_count.get(), stream_count.get(), hidden_size.get()],
            size_of::<u16>(),
        );
        let weight_bytes = checked_region_byte_count(
            &[stream_count.get(), stream_count.get(), hidden_size.get()],
            size_of::<u16>(),
        );
        let block_bytes =
            checked_region_byte_count(&[token_count.get(), hidden_size.get()], size_of::<u16>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::StreamInjectInputStreams,
                allocation: input_streams,
                required_byte_count: streams_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::StreamInjectNormedStreams,
                allocation: normed_streams,
                required_byte_count: streams_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::StreamInjectWeight,
                allocation: block_inject_weight,
                required_byte_count: weight_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::StreamInjectBlockOutput,
                allocation: block_output,
                required_byte_count: block_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::StreamInjectOutputStreams,
                allocation: output_streams,
                required_byte_count: streams_bytes,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4HyperConnectionKernelsError::BufferArgumentRejected)
    }
}
