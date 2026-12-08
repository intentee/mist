use std::ffi::c_void;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_function::CudaFunction;
use mist_cuda_driver_api::cuda_kernel_execution_configuration::CudaKernelExecutionConfiguration;
use mist_cuda_driver_api::cuda_module::CudaModule;

use crate::accumulate_gptq_block_errors_into_pending_updates::AccumulateGptqBlockErrorsIntoPendingUpdates;
use crate::cholesky_block::CholeskyBlock;
use crate::cuda_gptq_kernels_error::CudaGptqKernelsError;
use crate::factor_cholesky_diagonal_block::FactorCholeskyDiagonalBlock;
use crate::gptq_kernel::GptqKernel;
use crate::gptq_kernel_launch::GptqKernelLaunch;
use crate::gptq_planned_launch::GptqPlannedLaunch;
use crate::loaded_gptq_kernel::LoadedGptqKernel;
use crate::round_doubles_to_floats::RoundDoublesToFloats;
use crate::sweep_gptq_column_block::SweepGptqColumnBlock;

#[derive(Debug)]
pub struct CudaGptqKernels {
    loaded_kernels: Vec<LoadedGptqKernel>,
}

impl CudaGptqKernels {
    /// # Errors
    ///
    /// Returns the [`CudaGptqKernelsError`] of a context that cannot be made current, of a module the driver does not load or of a kernel function missing from it.
    pub fn load(device: &CudaDevice) -> Result<Self, CudaGptqKernelsError> {
        device
            .make_current()
            .map_err(CudaGptqKernelsError::ContextNotMadeCurrent)
            .and_then(|()| {
                GptqKernel::all()
                    .into_iter()
                    .map(Self::load_kernel)
                    .collect::<Result<Vec<LoadedGptqKernel>, CudaGptqKernelsError>>()
            })
            .map(|loaded_kernels| Self { loaded_kernels })
    }

    /// # Errors
    ///
    /// Returns the [`CudaGptqKernelsError`] of an empty block, of a block outside the columns, of a buffer too small for its Cholesky factor, its unswept-weights-and-swept-errors buffer or its pending updates, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn accumulate_gptq_block_errors_into_pending_updates(
        &self,
        device: &CudaDevice,
        accumulate_gptq_block_errors_into_pending_updates: AccumulateGptqBlockErrorsIntoPendingUpdates,
    ) -> Result<(), CudaGptqKernelsError> {
        self.validate_then_launch_and_await(
            device,
            GptqKernelLaunch::AccumulateGptqBlockErrorsIntoPendingUpdates(
                accumulate_gptq_block_errors_into_pending_updates,
            ),
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaGptqKernelsError`] of a block outside the matrix, of a buffer too small for its matrix or failed pivot row, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn factor_cholesky_diagonal_block(
        &self,
        device: &CudaDevice,
        factor_cholesky_diagonal_block: FactorCholeskyDiagonalBlock,
    ) -> Result<(), CudaGptqKernelsError> {
        self.validate_then_launch_and_await(
            device,
            GptqKernelLaunch::FactorCholeskyDiagonalBlock(factor_cholesky_diagonal_block),
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaGptqKernelsError`] of a buffer too small for its doubles or floats, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn round_doubles_to_floats(
        &self,
        device: &CudaDevice,
        round_doubles_to_floats: RoundDoublesToFloats,
    ) -> Result<(), CudaGptqKernelsError> {
        self.validate_then_launch_and_await(
            device,
            GptqKernelLaunch::RoundDoublesToFloats(round_doubles_to_floats),
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaGptqKernelsError`] of a block outside the matrix or without trailing columns, of a buffer too small for its matrix, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn solve_cholesky_panel(
        &self,
        device: &CudaDevice,
        block: CholeskyBlock,
    ) -> Result<(), CudaGptqKernelsError> {
        self.validate_then_launch_and_await(device, GptqKernelLaunch::SolveCholeskyPanel(block))
    }

    /// # Errors
    ///
    /// Returns the [`CudaGptqKernelsError`] of an empty block, of a block outside the columns, of scales that do not cover the columns, of a buffer too small for its operands, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn sweep_gptq_column_block(
        &self,
        device: &CudaDevice,
        sweep_gptq_column_block: SweepGptqColumnBlock,
    ) -> Result<(), CudaGptqKernelsError> {
        self.validate_then_launch_and_await(
            device,
            GptqKernelLaunch::SweepGptqColumnBlock(sweep_gptq_column_block),
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaGptqKernelsError`] of a context that cannot be made current or of a module the driver does not unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), CudaGptqKernelsError> {
        device
            .make_current()
            .map_err(CudaGptqKernelsError::ContextNotMadeCurrent)
            .and_then(|()| {
                self.loaded_kernels.into_iter().try_for_each(
                    |LoadedGptqKernel { kernel, module, .. }| {
                        module.unload().map_err(|source| {
                            CudaGptqKernelsError::KernelModuleNotUnloaded { kernel, source }
                        })
                    },
                )
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaGptqKernelsError`] of a block outside the matrix or without trailing columns, of a buffer too small for its matrix, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn update_cholesky_trailing_rows(
        &self,
        device: &CudaDevice,
        block: CholeskyBlock,
    ) -> Result<(), CudaGptqKernelsError> {
        self.validate_then_launch_and_await(
            device,
            GptqKernelLaunch::UpdateCholeskyTrailingRows(block),
        )
    }

    fn kernel_function(
        kernel: GptqKernel,
        module: &CudaModule,
    ) -> Result<CudaFunction, CudaGptqKernelsError> {
        module
            .function(kernel.function_name())
            .map_err(|source| CudaGptqKernelsError::KernelFunctionNotFound { kernel, source })
    }

    fn launch(
        &self,
        GptqPlannedLaunch {
            kernel,
            block_count,
            threads_per_block,
        }: GptqPlannedLaunch,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), CudaGptqKernelsError> {
        self.loaded_kernels
            .get(kernel.ordinal())
            .ok_or(CudaGptqKernelsError::KernelAbsentFromLoadedKernels { kernel })
            .and_then(|&LoadedGptqKernel { function, .. }| {
                function
                    .launch_as_programmatic_dependent(
                        CudaKernelExecutionConfiguration {
                            block_count_x: block_count,
                            block_count_y: 1,
                            threads_per_block,
                            dynamic_shared_memory_bytes: 0,
                        },
                        kernel_parameters,
                    )
                    .map_err(|source| CudaGptqKernelsError::KernelNotLaunched { kernel, source })
            })
    }

    fn launch_accumulate_gptq_block_errors_into_pending_updates(
        &self,
        AccumulateGptqBlockErrorsIntoPendingUpdates {
            hessian_upper_cholesky_factor,
            column_count,
            row_count,
            block_start,
            block_end,
            unswept_weights_and_swept_errors,
            pending_updates,
        }: AccumulateGptqBlockErrorsIntoPendingUpdates,
        planned: GptqPlannedLaunch,
    ) -> Result<(), CudaGptqKernelsError> {
        let mut hessian_upper_cholesky_factor_pointer =
            hessian_upper_cholesky_factor.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut row_count_argument = row_count.get();
        let mut block_start_argument = block_start.get();
        let mut block_end_argument = block_end.get();
        let mut unswept_weights_and_swept_errors_pointer =
            unswept_weights_and_swept_errors.device_pointer;
        let mut pending_updates_pointer = pending_updates.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut hessian_upper_cholesky_factor_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut block_start_argument).cast(),
                (&raw mut block_end_argument).cast(),
                (&raw mut unswept_weights_and_swept_errors_pointer).cast(),
                (&raw mut pending_updates_pointer).cast(),
            ],
        )
    }

    fn launch_factor_cholesky_diagonal_block(
        &self,
        FactorCholeskyDiagonalBlock {
            block,
            failed_pivot_row,
        }: FactorCholeskyDiagonalBlock,
        planned: GptqPlannedLaunch,
    ) -> Result<(), CudaGptqKernelsError> {
        let CholeskyBlock {
            matrix,
            column_count,
            block_start,
            block_end,
        } = block;
        let mut matrix_pointer = matrix.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut block_start_argument = block_start;
        let mut block_end_argument = block_end.get();
        let mut failed_pivot_row_pointer = failed_pivot_row.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut matrix_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut block_start_argument).cast(),
                (&raw mut block_end_argument).cast(),
                (&raw mut failed_pivot_row_pointer).cast(),
            ],
        )
    }

    fn launch_gptq_kernel(
        &self,
        launch: GptqKernelLaunch,
        planned: GptqPlannedLaunch,
    ) -> Result<(), CudaGptqKernelsError> {
        match launch {
            GptqKernelLaunch::AccumulateGptqBlockErrorsIntoPendingUpdates(arguments) => {
                self.launch_accumulate_gptq_block_errors_into_pending_updates(arguments, planned)
            }
            GptqKernelLaunch::FactorCholeskyDiagonalBlock(arguments) => {
                self.launch_factor_cholesky_diagonal_block(arguments, planned)
            }
            GptqKernelLaunch::RoundDoublesToFloats(arguments) => {
                self.launch_round_doubles_to_floats(arguments, planned)
            }
            GptqKernelLaunch::SweepGptqColumnBlock(arguments) => {
                self.launch_sweep_gptq_column_block(arguments, planned)
            }
            GptqKernelLaunch::SolveCholeskyPanel(block)
            | GptqKernelLaunch::UpdateCholeskyTrailingRows(block) => {
                self.launch_with_cholesky_block_arguments(block, planned)
            }
        }
    }

    fn launch_round_doubles_to_floats(
        &self,
        RoundDoublesToFloats {
            doubles,
            element_count,
            floats,
        }: RoundDoublesToFloats,
        planned: GptqPlannedLaunch,
    ) -> Result<(), CudaGptqKernelsError> {
        let mut doubles_pointer = doubles.device_pointer;
        let mut element_count_argument = element_count.get();
        let mut floats_pointer = floats.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut doubles_pointer).cast(),
                (&raw mut element_count_argument).cast(),
                (&raw mut floats_pointer).cast(),
            ],
        )
    }

    fn launch_sweep_gptq_column_block(
        &self,
        SweepGptqColumnBlock {
            hessian_upper_cholesky_factor,
            column_count,
            row_count,
            block_start,
            block_end,
            unswept_weights_and_swept_errors,
            pending_updates,
            group_scales,
            scales_per_row,
            columns_per_scale,
            column_of_each_position,
            codes,
            ..
        }: SweepGptqColumnBlock,
        planned: GptqPlannedLaunch,
    ) -> Result<(), CudaGptqKernelsError> {
        let mut hessian_upper_cholesky_factor_pointer =
            hessian_upper_cholesky_factor.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut row_count_argument = row_count.get();
        let mut block_start_argument = block_start;
        let mut block_end_argument = block_end.get();
        let mut unswept_weights_and_swept_errors_pointer =
            unswept_weights_and_swept_errors.device_pointer;
        let mut pending_updates_pointer = pending_updates.device_pointer;
        let mut group_scales_pointer = group_scales.device_pointer;
        let mut scales_per_row_argument = scales_per_row.get();
        let mut columns_per_scale_argument = columns_per_scale.get();
        let mut column_of_each_position_pointer = column_of_each_position.device_pointer;
        let mut codes_pointer = codes.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut hessian_upper_cholesky_factor_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut block_start_argument).cast(),
                (&raw mut block_end_argument).cast(),
                (&raw mut unswept_weights_and_swept_errors_pointer).cast(),
                (&raw mut pending_updates_pointer).cast(),
                (&raw mut group_scales_pointer).cast(),
                (&raw mut scales_per_row_argument).cast(),
                (&raw mut columns_per_scale_argument).cast(),
                (&raw mut column_of_each_position_pointer).cast(),
                (&raw mut codes_pointer).cast(),
            ],
        )
    }

    fn launch_with_cholesky_block_arguments(
        &self,
        CholeskyBlock {
            matrix,
            column_count,
            block_start,
            block_end,
        }: CholeskyBlock,
        planned: GptqPlannedLaunch,
    ) -> Result<(), CudaGptqKernelsError> {
        let mut matrix_pointer = matrix.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut block_start_argument = block_start;
        let mut block_end_argument = block_end.get();

        self.launch(
            planned,
            &mut [
                (&raw mut matrix_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut block_start_argument).cast(),
                (&raw mut block_end_argument).cast(),
            ],
        )
    }

    fn load_kernel(kernel: GptqKernel) -> Result<LoadedGptqKernel, CudaGptqKernelsError> {
        CudaModule::loaded(kernel.cubin())
            .map_err(|source| CudaGptqKernelsError::KernelModuleNotLoaded { kernel, source })
            .and_then(|module| {
                Self::kernel_function(kernel, &module).map(|function| LoadedGptqKernel {
                    kernel,
                    module,
                    function,
                })
            })
    }

    fn validate_then_launch_and_await(
        &self,
        device: &CudaDevice,
        launch: GptqKernelLaunch,
    ) -> Result<(), CudaGptqKernelsError> {
        let planned = launch.planned_launch();

        launch
            .validate()
            .and_then(|()| {
                device
                    .make_current()
                    .map_err(CudaGptqKernelsError::ContextNotMadeCurrent)
            })
            .and_then(|()| self.launch_gptq_kernel(launch, planned))
            .and_then(|()| {
                device
                    .synchronize()
                    .map_err(|source| CudaGptqKernelsError::KernelNotCompleted {
                        kernel: planned.kernel,
                        source,
                    })
            })
    }
}

#[cfg(test)]
mod tests {
    use mist_cuda_driver_api::cuda_device::CudaDevice;
    use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
    use mist_cuda_driver_api::cuda_module::CudaModule;
    use mist_cuda_driver_api::cuda_status::CudaStatus;

    use super::CudaGptqKernels;
    use crate::cuda_gptq_kernels_error::CudaGptqKernelsError;
    use crate::gptq_kernel::GptqKernel;

    #[test]
    fn a_gptq_kernel_function_absent_from_the_module_names_the_kernel() {
        let device = CudaDevice::open(0).unwrap();

        device.make_current().unwrap();

        let module = CudaModule::loaded(GptqKernel::RoundDoublesToFloats.cubin()).unwrap();

        assert!(matches!(
            CudaGptqKernels::kernel_function(GptqKernel::SolveCholeskyPanel, &module),
            Err(CudaGptqKernelsError::KernelFunctionNotFound {
                kernel: GptqKernel::SolveCholeskyPanel,
                source: CudaDriverError::ModuleFunctionNotFound(CudaStatus { code: 500 })
            })
        ));
    }
}
