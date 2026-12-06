use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::ADD_RMS_NORM_MAX_COLUMNS_PER_THREAD;
use crate::constants::MAX_THREADS_PER_BLOCK;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::without_buffers::WithoutBuffers;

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
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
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
        let max_column_count =
            MAX_THREADS_PER_BLOCK.saturating_mul(ADD_RMS_NORM_MAX_COLUMNS_PER_THREAD);

        (column_count.get() <= max_column_count)
            .then_some(())
            .ok_or_else(
                || CudaKernelsError::AddRmsNormRowsColumnsPastBlockCapacity {
                    column_count: column_count.get(),
                    max_column_count,
                },
            )
            .and_then(|()| {
                [
                    BufferRequirement {
                        argument: KernelBufferArgument::AddRmsNormRowsResidualRows,
                        allocation: residual_rows,
                        required_byte_count: rows_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::AddRmsNormRowsBranchRows,
                        allocation: branch_rows,
                        required_byte_count: rows_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::AddRmsNormRowsSumRows,
                        allocation: sum_rows,
                        required_byte_count: rows_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::AddRmsNormRowsScale,
                        allocation: scale,
                        required_byte_count: checked_region_byte_count(
                            &[column_count.get()],
                            size_of::<f32>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::AddRmsNormRowsNormalizedRows,
                        allocation: normalized_rows,
                        required_byte_count: rows_byte_count,
                    },
                ]
                .into_iter()
                .try_for_each(BufferRequirement::ensure_satisfied)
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
