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
pub struct AddRmsNormRows<TCount = NonZeroU32> {
    pub residual_rows: CudaDeviceRegion,
    pub branch_rows: CudaDeviceRegion,
    pub sum_rows: CudaDeviceRegion,
    pub scale: CudaDeviceRegion,
    pub epsilon: f64,
    pub token_count: TCount,
    pub column_count: NonZeroU32,
    pub normalized_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> AddRmsNormRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> AddRmsNormRows {
        let Self {
            residual_rows,
            branch_rows,
            sum_rows,
            scale,
            epsilon,
            token_count,
            column_count,
            normalized_rows,
        } = self;

        AddRmsNormRows {
            residual_rows,
            branch_rows,
            sum_rows,
            scale,
            epsilon,
            token_count: token_count.resolve(counts),
            column_count,
            normalized_rows,
        }
    }
}

impl AddRmsNormRows {
    pub(crate) fn validate_for_kernel(
        &self,
        kernel: NormalizationKernel,
    ) -> Result<(), NormalizationKernelsError> {
        let &Self {
            residual_rows,
            branch_rows,
            sum_rows,
            scale,
            token_count,
            column_count,
            normalized_rows,
            ..
        } = self;
        let rows_byte_count =
            checked_region_byte_count(&[token_count.get(), column_count.get()], size_of::<u16>());
        let bf16_operand = |argument, rows| RmsNormVectorOperand {
            argument,
            region: rows,
            element_byte_count: size_of::<u16>(),
        };

        RmsNormVectorLayout {
            kernel,
            column_count,
            operands: &[
                bf16_operand(
                    NormalizationBufferArgument::AddRmsNormRowsResidualRows,
                    residual_rows,
                ),
                bf16_operand(
                    NormalizationBufferArgument::AddRmsNormRowsBranchRows,
                    branch_rows,
                ),
                bf16_operand(NormalizationBufferArgument::AddRmsNormRowsSumRows, sum_rows),
                RmsNormVectorOperand {
                    argument: NormalizationBufferArgument::AddRmsNormRowsScale,
                    region: scale,
                    element_byte_count: size_of::<f32>(),
                },
                bf16_operand(
                    NormalizationBufferArgument::AddRmsNormRowsNormalizedRows,
                    normalized_rows,
                ),
            ],
        }
        .validate()
        .and_then(|()| {
            [
                BufferArgumentRequiredBytes {
                    argument: NormalizationBufferArgument::AddRmsNormRowsResidualRows,
                    allocation: residual_rows,
                    required_byte_count: rows_byte_count,
                },
                BufferArgumentRequiredBytes {
                    argument: NormalizationBufferArgument::AddRmsNormRowsBranchRows,
                    allocation: branch_rows,
                    required_byte_count: rows_byte_count,
                },
                BufferArgumentRequiredBytes {
                    argument: NormalizationBufferArgument::AddRmsNormRowsSumRows,
                    allocation: sum_rows,
                    required_byte_count: rows_byte_count,
                },
                BufferArgumentRequiredBytes {
                    argument: NormalizationBufferArgument::AddRmsNormRowsScale,
                    allocation: scale,
                    required_byte_count: checked_region_byte_count(
                        &[column_count.get()],
                        size_of::<f32>(),
                    ),
                },
                BufferArgumentRequiredBytes {
                    argument: NormalizationBufferArgument::AddRmsNormRowsNormalizedRows,
                    allocation: normalized_rows,
                    required_byte_count: rows_byte_count,
                },
            ]
            .into_iter()
            .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
            .map_err(NormalizationKernelsError::BufferArgumentRejected)
        })
    }
}

impl<TCount> WithoutBuffers for AddRmsNormRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            residual_rows: self.residual_rows.without_buffers(),
            branch_rows: self.branch_rows.without_buffers(),
            sum_rows: self.sum_rows.without_buffers(),
            scale: self.scale.without_buffers(),
            normalized_rows: self.normalized_rows.without_buffers(),
            ..self
        }
    }
}
