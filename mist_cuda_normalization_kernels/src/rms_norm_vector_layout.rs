use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::constants::MAX_THREADS_PER_BLOCK;
use mist_cuda_kernel_buffer_argument_checks::constants::BF16_ELEMENTS_PER_VECTOR_ACCESS;
use mist_cuda_kernel_buffer_argument_checks::constants::VECTOR_ACCESS_BYTES;
use mist_cuda_kernel_buffer_argument_checks::row_buffer_sixteen_byte_access_check::RowBufferSixteenByteAccessCheck;

use crate::constants::RMS_NORM_MAX_VECTORS_PER_THREAD;
use crate::normalization_kernel::NormalizationKernel;
use crate::normalization_kernels_error::NormalizationKernelsError;
use crate::rms_norm_vector_operand::RmsNormVectorOperand;

pub struct RmsNormVectorLayout<'operands> {
    pub kernel: NormalizationKernel,
    pub column_count: NonZeroU32,
    pub operands: &'operands [RmsNormVectorOperand],
}

impl RmsNormVectorLayout<'_> {
    pub fn validate(&self) -> Result<(), NormalizationKernelsError> {
        let &Self {
            kernel,
            column_count,
            operands,
        } = self;
        let max_column_count = MAX_THREADS_PER_BLOCK
            .saturating_mul(RMS_NORM_MAX_VECTORS_PER_THREAD)
            .saturating_mul(BF16_ELEMENTS_PER_VECTOR_ACCESS.get());

        column_count
            .get()
            .is_multiple_of(BF16_ELEMENTS_PER_VECTOR_ACCESS.get())
            .then_some(())
            .ok_or_else(
                || NormalizationKernelsError::RmsNormColumnCountNotWholeVectors {
                    kernel,
                    column_count: column_count.get(),
                    columns_per_vector: BF16_ELEMENTS_PER_VECTOR_ACCESS.get(),
                },
            )
            .and_then(|()| {
                (column_count.get() <= max_column_count)
                    .then_some(())
                    .ok_or_else(
                        || NormalizationKernelsError::RmsNormColumnsPastBlockCapacity {
                            kernel,
                            column_count: column_count.get(),
                            max_column_count,
                        },
                    )
            })
            .and_then(|()| {
                operands
                    .iter()
                    .find(
                        |&&RmsNormVectorOperand {
                             region,
                             element_byte_count,
                             ..
                         }| {
                            !RowBufferSixteenByteAccessCheck {
                                rows: region,
                                row_element_count: column_count,
                                element_byte_count,
                            }
                            .admits_sixteen_byte_access()
                        },
                    )
                    .map_or(Ok(()), |&RmsNormVectorOperand { argument, .. }| {
                        Err(NormalizationKernelsError::RmsNormArgumentNotVectorAligned {
                            kernel,
                            argument,
                            alignment_bytes: u32::from(VECTOR_ACCESS_BYTES),
                        })
                    })
            })
    }
}
