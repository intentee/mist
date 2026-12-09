use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::paged_attention_buffer_argument::PagedAttentionBufferArgument;
use crate::paged_attention_kernels_error::PagedAttentionKernelsError;

#[derive(Clone, Copy, Debug)]
pub struct BinaryElementwiseArguments {
    pub first_input: CudaDeviceRegion,
    pub second_input: CudaDeviceRegion,
    pub element_count: NonZeroU32,
    pub output: CudaDeviceRegion,
}

impl BinaryElementwiseArguments {
    pub(crate) fn validate(
        &self,
        [first_input_argument, second_input_argument, output_argument]: [PagedAttentionBufferArgument;
            3],
    ) -> Result<(), PagedAttentionKernelsError> {
        let &Self {
            first_input,
            second_input,
            element_count,
            output,
        } = self;
        let byte_count = checked_region_byte_count(&[element_count.get()], size_of::<u16>());

        [
            BufferArgumentRequiredBytes {
                argument: first_input_argument,
                allocation: first_input,
                required_byte_count: byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: second_input_argument,
                allocation: second_input,
                required_byte_count: byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: output_argument,
                allocation: output,
                required_byte_count: byte_count,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
    }
}
