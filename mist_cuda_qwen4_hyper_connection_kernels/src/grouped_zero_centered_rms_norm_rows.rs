use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::qwen4_hyper_connection_buffer_argument::Qwen4HyperConnectionBufferArgument;
use crate::qwen4_hyper_connection_kernels_error::Qwen4HyperConnectionKernelsError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupedZeroCenteredRmsNormRows {
    pub input_rows: CudaDeviceRegion,
    pub unit_offset_weight: CudaDeviceRegion,
    pub epsilon: f64,
    pub group_count: NonZeroU32,
    pub group_size: NonZeroU32,
    pub token_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl GroupedZeroCenteredRmsNormRows {
    pub(crate) fn validate(&self) -> Result<u32, Qwen4HyperConnectionKernelsError> {
        let &Self {
            input_rows,
            unit_offset_weight,
            group_count,
            group_size,
            token_count,
            output_rows,
            ..
        } = self;

        let total_groups = token_count
            .get()
            .checked_mul(group_count.get())
            .ok_or(Qwen4HyperConnectionKernelsError::GridCountOverflow)?;
        let rows_bytes = checked_region_byte_count(
            &[token_count.get(), group_count.get(), group_size.get()],
            size_of::<u16>(),
        );
        let weight_bytes =
            checked_region_byte_count(&[group_count.get(), group_size.get()], size_of::<u16>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::GroupedZeroCenteredRmsNormInputRows,
                allocation: input_rows,
                required_byte_count: rows_bytes,
            },
            BufferArgumentRequiredBytes {
                argument:
                    Qwen4HyperConnectionBufferArgument::GroupedZeroCenteredRmsNormUnitOffsetWeight,
                allocation: unit_offset_weight,
                required_byte_count: weight_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4HyperConnectionBufferArgument::GroupedZeroCenteredRmsNormOutputRows,
                allocation: output_rows,
                required_byte_count: rows_bytes,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4HyperConnectionKernelsError::BufferArgumentRejected)
        .map(|()| total_groups)
    }
}
