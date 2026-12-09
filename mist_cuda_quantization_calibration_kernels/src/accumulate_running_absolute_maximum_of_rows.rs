use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::quantization_calibration_buffer_argument::QuantizationCalibrationBufferArgument;
use crate::quantization_calibration_kernels_error::QuantizationCalibrationKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AccumulateRunningAbsoluteMaximumOfRows<TCount = NonZeroU32> {
    pub rows: CudaDeviceRegion,
    pub row_count: TCount,
    pub column_count: NonZeroU32,
    pub running_maximum: CudaDeviceRegion,
}

impl<TCount: CountExpression> AccumulateRunningAbsoluteMaximumOfRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> AccumulateRunningAbsoluteMaximumOfRows {
        let Self {
            rows,
            row_count,
            column_count,
            running_maximum,
        } = self;

        AccumulateRunningAbsoluteMaximumOfRows {
            rows,
            row_count: row_count.resolve(counts),
            column_count,
            running_maximum,
        }
    }
}

impl AccumulateRunningAbsoluteMaximumOfRows {
    pub(crate) fn validate(&self) -> Result<(), QuantizationCalibrationKernelsError> {
        let &Self {
            rows,
            row_count,
            column_count,
            running_maximum,
        } = self;

        [
            BufferArgumentRequiredBytes {
                argument: QuantizationCalibrationBufferArgument::AccumulateRunningAbsoluteMaximumOfRowsRows,
                allocation: rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get(), column_count.get()],
                    size_of::<u16>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: QuantizationCalibrationBufferArgument::AccumulateRunningAbsoluteMaximumOfRowsMaximum,
                allocation: running_maximum,
                required_byte_count: checked_region_byte_count(&[1], size_of::<f32>()),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(QuantizationCalibrationKernelsError::BufferArgumentRejected)
    }
}

impl<TCount> WithoutBuffers for AccumulateRunningAbsoluteMaximumOfRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            rows: self.rows.without_buffers(),
            running_maximum: self.running_maximum.without_buffers(),
            ..self
        }
    }
}
