use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_gptq_kernels::cholesky_block::CholeskyBlock;
use mist_cuda_gptq_kernels::cuda_gptq_kernels::CudaGptqKernels;
use mist_cuda_gptq_kernels::factor_cholesky_diagonal_block::FactorCholeskyDiagonalBlock;
use mist_cuda_gptq_kernels::round_doubles_to_floats::RoundDoublesToFloats;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_gptq_hessian_conditioning::constants::CHOLESKY_BLOCK_COLUMNS;
use mist_gptq_hessian_conditioning::gptq_problem::GptqProblem;

use crate::constants::NO_FAILED_PIVOT_ROW;
use crate::cuda_factored_hessian::CudaFactoredHessian;
use crate::cuda_gptq_error::CudaGptqError;
use crate::cuda_gptq_regions::CudaGptqRegions;
use crate::cuda_gptq_solver_capacity::CudaGptqSolverCapacity;

#[derive(Debug)]
pub struct CudaGptqSolver {
    arena: CudaDeviceAllocation,
    regions: CudaGptqRegions<CudaDeviceRegion>,
    kernels: CudaGptqKernels,
}

impl CudaGptqSolver {
    /// # Errors
    ///
    /// Returns the [`CudaGptqError`] of GPTQ kernels the device cannot load, or of a capacity whose arena does not fit usize bytes or that the device cannot allocate.
    pub fn reserve(
        device: &CudaDevice,
        capacity: CudaGptqSolverCapacity,
    ) -> Result<Self, CudaGptqError> {
        CudaGptqKernels::load(device)
            .map_err(CudaGptqError::KernelsNotLoaded)
            .and_then(|kernels| {
                CudaGptqRegions::byte_counts_of(capacity).and_then(|byte_counts| {
                    byte_counts
                        .arena_byte_count(capacity)
                        .and_then(|arena_byte_count| {
                            device
                                .allocate_memory(arena_byte_count)
                                .map_err(CudaGptqError::ArenaNotAllocated)
                        })
                        .and_then(|arena| {
                            byte_counts.carved(&arena).map(|regions| Self {
                                arena,
                                regions,
                                kernels,
                            })
                        })
                })
            })
    }

    #[must_use]
    pub const fn arena_byte_count(&self) -> usize {
        self.arena.region.byte_count
    }

    /// # Errors
    ///
    /// Returns the [`CudaGptqError`] of a Hessian whose elements exceed u32 or the arena, or that the device cannot round or read.
    pub fn f32_square_hessian_holding_upper_triangle(
        &self,
        device: &CudaDevice,
        gram: &CudaDeviceRegion,
        column_count: NonZeroU32,
    ) -> Result<Vec<f32>, CudaGptqError> {
        column_count
            .checked_mul(column_count)
            .ok_or(CudaGptqError::HessianElementsExceedU32 { column_count })
            .and_then(|element_count| {
                self.kernels
                    .round_doubles_to_floats(
                        device,
                        RoundDoublesToFloats {
                            doubles: *gram,
                            element_count,
                            floats: self.regions.hessian_upper_cholesky_factor,
                        },
                    )
                    .map_err(CudaGptqError::HessianNotConvertedToFloats)
                    .and_then(|()| {
                        checked_region_byte_count(&[element_count.get()], size_of::<f32>())
                            .ok_or(CudaGptqError::HessianBytesExceedUsize { element_count })
                    })
                    .and_then(|byte_count| {
                        let mut bytes = vec![0_u8; byte_count];

                        device
                            .copy_from_device(
                                &self.regions.hessian_upper_cholesky_factor,
                                0,
                                &mut bytes,
                            )
                            .map_err(CudaGptqError::HessianNotDownloaded)
                            .and_then(|()| {
                                F32Dtype
                                    .decode_to_f32(&bytes)
                                    .ok_or(CudaGptqError::HessianBytesNotWholeFloats)
                            })
                    })
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaGptqError`] of a Hessian that does not fit the arena, that is not positive definite after damping, or that the device cannot factor.
    pub fn factored_hessian<'solver>(
        &'solver mut self,
        device: &'solver CudaDevice,
        problem: &'solver GptqProblem,
    ) -> Result<CudaFactoredHessian<'solver>, CudaGptqError> {
        let kernels = &self.kernels;
        let regions = &mut self.regions;

        NonZeroU32::try_from(problem.column_count)
            .map_err(CudaGptqError::ColumnCountExceedsU32)
            .and_then(|column_count| {
                problem
                    .column_of_each_position
                    .iter()
                    .map(|&column| u32::try_from(column).map(u32::to_le_bytes))
                    .collect::<Result<Vec<[u8; 4]>, _>>()
                    .map_err(CudaGptqError::ColumnIndexExceedsU32)
                    .and_then(|column_of_each_position| {
                        device
                            .copy_to_device(
                                &regions.column_of_each_position,
                                0,
                                column_of_each_position.as_flattened(),
                            )
                            .map_err(CudaGptqError::ColumnOfEachPositionNotUploaded)
                    })
                    .and_then(|()| {
                        device
                            .copy_to_device(
                                &regions.hessian_upper_cholesky_factor,
                                0,
                                &F32Dtype.encode_from_f32(&problem.damped_permuted_upper_hessian),
                            )
                            .map_err(CudaGptqError::HessianNotUploaded)
                    })
                    .and_then(|()| {
                        device
                            .copy_to_device(
                                &regions.failed_pivot_row,
                                0,
                                &NO_FAILED_PIVOT_ROW.to_le_bytes(),
                            )
                            .map_err(CudaGptqError::FailedPivotRowNotReset)
                    })
                    .and_then(|()| Self::factor_blocks(kernels, device, regions, column_count))
                    .and_then(|()| {
                        let mut failed_pivot_row = [0_u8; 4];

                        device
                            .copy_from_device(&regions.failed_pivot_row, 0, &mut failed_pivot_row)
                            .map_err(CudaGptqError::FailedPivotRowNotRead)
                            .and_then(|()| {
                                Self::reject_failed_cholesky_factorization(
                                    problem,
                                    u32::from_le_bytes(failed_pivot_row),
                                )
                            })
                    })
                    .map(|()| CudaFactoredHessian {
                        kernels,
                        device,
                        problem,
                        regions,
                        column_count,
                    })
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaGptqError`] of GPTQ kernels the device does not unload or of an arena it does not free; it frees the arena in both cases.
    pub fn released(self, device: &CudaDevice) -> Result<(), CudaGptqError> {
        let kernels_unloaded = self
            .kernels
            .unload(device)
            .map_err(CudaGptqError::KernelsNotUnloaded);
        let arena_freed = device
            .free_memory(self.arena)
            .map_err(CudaGptqError::ArenaNotFreed);

        kernels_unloaded.and(arena_freed)
    }

    fn factor_blocks(
        kernels: &CudaGptqKernels,
        device: &CudaDevice,
        &CudaGptqRegions {
            hessian_upper_cholesky_factor,
            failed_pivot_row,
            ..
        }: &CudaGptqRegions<CudaDeviceRegion>,
        column_count: NonZeroU32,
    ) -> Result<(), CudaGptqError> {
        let block_columns = NonZeroU32::from(CHOLESKY_BLOCK_COLUMNS);

        (0..column_count.get())
            .step_by(usize::from(CHOLESKY_BLOCK_COLUMNS.get()))
            .try_for_each(|block_start| {
                let block = CholeskyBlock {
                    matrix: hessian_upper_cholesky_factor,
                    column_count,
                    block_start,
                    block_end: block_columns.saturating_add(block_start).min(column_count),
                };

                kernels
                    .factor_cholesky_diagonal_block(
                        device,
                        FactorCholeskyDiagonalBlock {
                            block,
                            failed_pivot_row,
                        },
                    )
                    .map_err(CudaGptqError::CholeskyDiagonalBlockNotFactored)
                    .and_then(|()| {
                        if block.block_end < column_count {
                            kernels
                                .solve_cholesky_panel(device, block)
                                .map_err(CudaGptqError::CholeskyPanelNotSolved)
                                .and_then(|()| {
                                    kernels
                                        .update_cholesky_trailing_rows(device, block)
                                        .map_err(CudaGptqError::CholeskyTrailingRowsNotUpdated)
                                })
                        } else {
                            Ok(())
                        }
                    })
            })
    }

    fn reject_failed_cholesky_factorization(
        GptqProblem {
            column_of_each_position,
            ..
        }: &GptqProblem,
        failed_pivot_row: u32,
    ) -> Result<(), CudaGptqError> {
        if failed_pivot_row == NO_FAILED_PIVOT_ROW {
            Ok(())
        } else {
            usize::try_from(failed_pivot_row)
                .ok()
                .and_then(|row| column_of_each_position.get(row))
                .ok_or(CudaGptqError::FailedPivotRowOutsideColumns {
                    row: failed_pivot_row,
                })
                .and_then(|&column| Err(CudaGptqError::HessianNotPositiveDefinite { column }))
        }
    }
}
