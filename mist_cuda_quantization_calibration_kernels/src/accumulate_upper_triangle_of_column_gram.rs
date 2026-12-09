use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::COLUMN_GRAM_KERNEL_SHAPES;
use crate::constants::F64_ALIGNMENT_BYTES;
use crate::quantization_calibration_buffer_argument::QuantizationCalibrationBufferArgument;
use crate::quantization_calibration_kernels_error::QuantizationCalibrationKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AccumulateUpperTriangleOfColumnGram<TCount = NonZeroU32> {
    pub rows: CudaDeviceRegion,
    pub row_count: TCount,
    pub column_count: NonZeroU32,
    pub gram: CudaDeviceRegion,
}

impl<TCount: CountExpression> AccumulateUpperTriangleOfColumnGram<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> AccumulateUpperTriangleOfColumnGram {
        let Self {
            rows,
            row_count,
            column_count,
            gram,
        } = self;

        AccumulateUpperTriangleOfColumnGram {
            rows,
            row_count: row_count.resolve(counts),
            column_count,
            gram,
        }
    }
}

impl AccumulateUpperTriangleOfColumnGram {
    pub(crate) const fn tile_count(&self) -> u32 {
        let tiles_per_side = self
            .column_count
            .get()
            .div_euclid(COLUMN_GRAM_KERNEL_SHAPES.tile_columns);

        tiles_per_side.saturating_mul(tiles_per_side)
    }

    pub(crate) fn validate(&self) -> Result<(), QuantizationCalibrationKernelsError> {
        let &Self {
            rows,
            row_count,
            column_count,
            gram,
        } = self;

        column_count
            .get()
            .is_multiple_of(COLUMN_GRAM_KERNEL_SHAPES.tile_columns)
            .then_some(())
            .ok_or_else(|| {
                QuantizationCalibrationKernelsError::AccumulateUpperTriangleOfColumnGramColumnsNotWholeTiles {
                    column_count: column_count.get(),
                    tile_columns: COLUMN_GRAM_KERNEL_SHAPES.tile_columns,
                }
            })
            .and_then(|()| {
                gram.device_pointer
                    .is_multiple_of(F64_ALIGNMENT_BYTES)
                    .then_some(())
                    .ok_or(
                        QuantizationCalibrationKernelsError::AccumulateUpperTriangleOfColumnGramGramNotF64Aligned {
                            device_pointer: gram.device_pointer,
                        },
                    )
            })
            .and_then(|()| {
                [
                    BufferArgumentRequiredBytes {
                        argument: QuantizationCalibrationBufferArgument::AccumulateUpperTriangleOfColumnGramRows,
                        allocation: rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count.get(), column_count.get()],
                            size_of::<u16>(),
                        ),
                    },
                    BufferArgumentRequiredBytes {
                        argument: QuantizationCalibrationBufferArgument::AccumulateUpperTriangleOfColumnGramGram,
                        allocation: gram,
                        required_byte_count: checked_region_byte_count(
                            &[column_count.get(), column_count.get()],
                            size_of::<f64>(),
                        ),
                    },
                ]
                .into_iter()
                .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
                .map_err(QuantizationCalibrationKernelsError::BufferArgumentRejected)
            })
    }
}

impl<TCount> WithoutBuffers for AccumulateUpperTriangleOfColumnGram<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            rows: self.rows.without_buffers(),
            gram: self.gram.without_buffers(),
            ..self
        }
    }
}
