use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::normalization_buffer_argument::NormalizationBufferArgument;
use crate::normalization_kernel::NormalizationKernel;
use crate::normalization_kernels_error::NormalizationKernelsError;
use crate::rms_norm_vector_layout::RmsNormVectorLayout;
use crate::rms_norm_vector_operand::RmsNormVectorOperand;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RmsNormRows<TCount = NonZeroU32> {
    pub input_rows: CudaDeviceRegion,
    pub scale: CudaDeviceRegion,
    pub epsilon: f64,
    pub token_count: TCount,
    pub column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> RmsNormRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> RmsNormRows {
        let Self {
            input_rows,
            scale,
            epsilon,
            token_count,
            column_count,
            output_rows,
        } = self;

        RmsNormRows {
            input_rows,
            scale,
            epsilon,
            token_count: token_count.resolve(counts),
            column_count,
            output_rows,
        }
    }
}

impl RmsNormRows {
    pub(crate) fn validate(&self) -> Result<(), NormalizationKernelsError> {
        let &Self {
            input_rows,
            scale,
            token_count,
            column_count,
            output_rows,
            ..
        } = self;

        let rows_byte_count =
            checked_region_byte_count(&[token_count.get(), column_count.get()], size_of::<u16>());

        RmsNormVectorLayout {
            kernel: NormalizationKernel::RmsNorm,
            column_count,
            operands: &[
                RmsNormVectorOperand {
                    argument: NormalizationBufferArgument::RmsNormRowsInputRows,
                    region: input_rows,
                    element_byte_count: size_of::<u16>(),
                },
                RmsNormVectorOperand {
                    argument: NormalizationBufferArgument::RmsNormRowsScale,
                    region: scale,
                    element_byte_count: size_of::<f32>(),
                },
                RmsNormVectorOperand {
                    argument: NormalizationBufferArgument::RmsNormRowsOutputRows,
                    region: output_rows,
                    element_byte_count: size_of::<u16>(),
                },
            ],
        }
        .validate()
        .and_then(|()| {
            BufferArgumentRequiredBytes {
                argument: NormalizationBufferArgument::RmsNormRowsInputRows,
                allocation: input_rows,
                required_byte_count: rows_byte_count,
            }
            .ensure_satisfied()
            .map_err(NormalizationKernelsError::BufferArgumentRejected)
            .and_then(|()| {
                BufferArgumentRequiredBytes {
                    argument: NormalizationBufferArgument::RmsNormRowsScale,
                    allocation: scale,
                    required_byte_count: checked_region_byte_count(
                        &[column_count.get()],
                        size_of::<f32>(),
                    ),
                }
                .ensure_satisfied()
                .map_err(NormalizationKernelsError::BufferArgumentRejected)
            })
            .and_then(|()| {
                BufferArgumentRequiredBytes {
                    argument: NormalizationBufferArgument::RmsNormRowsOutputRows,
                    allocation: output_rows,
                    required_byte_count: rows_byte_count,
                }
                .ensure_satisfied()
                .map_err(NormalizationKernelsError::BufferArgumentRejected)
            })
        })
    }
}

impl<TCount> WithoutBuffers for RmsNormRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            input_rows: self.input_rows.without_buffers(),
            scale: self.scale.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}
