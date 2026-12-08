use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_gptq_error::CudaGptqError;
use crate::cuda_gptq_solver_capacity::CudaGptqSolverCapacity;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaGptqRegions<TRegion> {
    pub hessian_upper_cholesky_factor: TRegion,
    pub unswept_weights_and_swept_errors: TRegion,
    pub pending_updates: TRegion,
    pub group_scales: TRegion,
    pub column_of_each_position: TRegion,
    pub failed_pivot_row: TRegion,
    pub codes: TRegion,
}

impl CudaGptqRegions<usize> {
    pub fn byte_counts_of(capacity: CudaGptqSolverCapacity) -> Result<Self, CudaGptqError> {
        let f32_byte_count = |element_count: usize| element_count.checked_mul(size_of::<f32>());

        usize::try_from(capacity.hessian_columns.get())
            .ok()
            .and_then(|column_count| {
                column_count
                    .checked_mul(column_count)
                    .and_then(f32_byte_count)
                    .and_then(|hessian_upper_cholesky_factor| {
                        f32_byte_count(capacity.tensor_weight_count.get()).and_then(|weights| {
                            f32_byte_count(capacity.tensor_group_scale_count.get()).and_then(
                                |group_scales| {
                                    column_count.checked_mul(size_of::<u32>()).map(
                                        |column_of_each_position| Self {
                                            hessian_upper_cholesky_factor,
                                            unswept_weights_and_swept_errors: weights,
                                            pending_updates: weights,
                                            group_scales,
                                            column_of_each_position,
                                            failed_pivot_row: size_of::<u32>(),
                                            codes: capacity.tensor_weight_count.get(),
                                        },
                                    )
                                },
                            )
                        })
                    })
            })
            .ok_or(CudaGptqError::ArenaByteCountOverflow { capacity })
    }

    pub fn arena_byte_count(
        &self,
        capacity: CudaGptqSolverCapacity,
    ) -> Result<usize, CudaGptqError> {
        self.byte_counts()
            .into_iter()
            .try_fold(0_usize, usize::checked_add)
            .ok_or(CudaGptqError::ArenaByteCountOverflow { capacity })
    }

    /// # Errors
    ///
    /// Returns [`CudaGptqError::ArenaNotCarved`] when the arena cannot hold the regions.
    pub fn carved(
        &self,
        arena: &CudaDeviceRegion,
    ) -> Result<CudaGptqRegions<CudaDeviceRegion>, CudaGptqError> {
        arena
            .consecutive_sub_regions(self.byte_counts())
            .map_err(CudaGptqError::ArenaNotCarved)
            .map(
                |[
                    hessian_upper_cholesky_factor,
                    unswept_weights_and_swept_errors,
                    pending_updates,
                    group_scales,
                    column_of_each_position,
                    failed_pivot_row,
                    codes,
                ]| CudaGptqRegions {
                    hessian_upper_cholesky_factor,
                    unswept_weights_and_swept_errors,
                    pending_updates,
                    group_scales,
                    column_of_each_position,
                    failed_pivot_row,
                    codes,
                },
            )
    }

    const fn byte_counts(&self) -> [usize; 7] {
        [
            self.hessian_upper_cholesky_factor,
            self.unswept_weights_and_swept_errors,
            self.pending_updates,
            self.group_scales,
            self.column_of_each_position,
            self.failed_pivot_row,
            self.codes,
        ]
    }
}
