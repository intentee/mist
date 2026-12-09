use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::constants::MAX_THREADS_PER_BLOCK;

use crate::constants::BF16_ELEMENTS_PER_VECTOR_LOAD;
use crate::constants::PROJECTION_TILE;
use crate::constants::RMS_NORM_MAX_VECTORS_PER_THREAD;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::rms_norm_vector_operand::RmsNormVectorOperand;

pub struct RmsNormVectorLayout<'operands> {
    pub kernel: CudaKernel,
    pub column_count: NonZeroU32,
    pub operands: &'operands [RmsNormVectorOperand],
}

impl RmsNormVectorLayout<'_> {
    pub fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            kernel,
            column_count,
            operands,
        } = self;
        let max_column_count = MAX_THREADS_PER_BLOCK
            .saturating_mul(RMS_NORM_MAX_VECTORS_PER_THREAD)
            .saturating_mul(BF16_ELEMENTS_PER_VECTOR_LOAD.get());

        column_count
            .get()
            .is_multiple_of(BF16_ELEMENTS_PER_VECTOR_LOAD.get())
            .then_some(())
            .ok_or_else(|| CudaKernelsError::RmsNormColumnCountNotWholeVectors {
                kernel,
                column_count: column_count.get(),
                columns_per_vector: BF16_ELEMENTS_PER_VECTOR_LOAD.get(),
            })
            .and_then(|()| {
                (column_count.get() <= max_column_count)
                    .then_some(())
                    .ok_or_else(|| CudaKernelsError::RmsNormColumnsPastBlockCapacity {
                        kernel,
                        column_count: column_count.get(),
                        max_column_count,
                    })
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
                            !PROJECTION_TILE.admits_vector_loads(
                                region,
                                column_count,
                                element_byte_count,
                            )
                        },
                    )
                    .map_or(Ok(()), |&RmsNormVectorOperand { argument, .. }| {
                        Err(CudaKernelsError::RmsNormArgumentNotVectorAligned {
                            kernel,
                            argument,
                            alignment_bytes: u32::from(PROJECTION_TILE.vector_load_bytes),
                        })
                    })
            })
    }
}
