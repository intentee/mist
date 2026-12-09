use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::quantization_calibration_buffer_argument::QuantizationCalibrationBufferArgument;
use crate::quantization_calibration_kernels_error::QuantizationCalibrationKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScatterRows<TCount = NonZeroU32> {
    pub rows: CudaDeviceRegion,
    pub row_count: TCount,
    pub column_count: NonZeroU32,
    pub destination_row_indices: CudaDeviceRegion,
    pub destination_rows: CudaDeviceRegion,
    pub destination_row_count: NonZeroU32,
}

impl<TCount: CountExpression> ScatterRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> ScatterRows {
        let Self {
            rows,
            row_count,
            column_count,
            destination_row_indices,
            destination_rows,
            destination_row_count,
        } = self;

        ScatterRows {
            rows,
            row_count: row_count.resolve(counts),
            column_count,
            destination_row_indices,
            destination_rows,
            destination_row_count,
        }
    }
}

impl ScatterRows {
    pub(crate) fn validate(&self) -> Result<(), QuantizationCalibrationKernelsError> {
        let &Self {
            rows,
            row_count,
            column_count,
            destination_row_indices,
            destination_rows,
            destination_row_count,
        } = self;

        [
            BufferArgumentRequiredBytes {
                argument: QuantizationCalibrationBufferArgument::ScatterRowsRows,
                allocation: rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get(), column_count.get()],
                    size_of::<u16>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: QuantizationCalibrationBufferArgument::ScatterRowsDestinationRowIndices,
                allocation: destination_row_indices,
                required_byte_count: checked_region_byte_count(
                    &[row_count.get()],
                    size_of::<u32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: QuantizationCalibrationBufferArgument::ScatterRowsDestinationRows,
                allocation: destination_rows,
                required_byte_count: checked_region_byte_count(
                    &[destination_row_count.get(), column_count.get()],
                    size_of::<u16>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(QuantizationCalibrationKernelsError::BufferArgumentRejected)
    }
}

impl<TCount> WithoutBuffers for ScatterRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            rows: self.rows.without_buffers(),
            destination_row_indices: self.destination_row_indices.without_buffers(),
            destination_rows: self.destination_rows.without_buffers(),
            ..self
        }
    }
}
