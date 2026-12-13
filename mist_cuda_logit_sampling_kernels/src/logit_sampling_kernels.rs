use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;

use crate::constants::SAMPLING_BLOCK_THREADS;
use crate::logit_sampling_kernel::LogitSamplingKernel;
use crate::logit_sampling_kernels_error::LogitSamplingKernelsError;
use crate::sample_logit_rows::SampleLogitRows;

#[derive(Debug)]
pub struct LogitSamplingKernels {
    kernels: LoadedCudaKernelFamily<LogitSamplingKernel>,
}

impl LogitSamplingKernels {
    /// # Errors
    ///
    /// Returns [`LogitSamplingKernelsError::KernelsNotLoaded`] when the CUDA module or kernel
    /// function cannot be loaded on `device`.
    pub fn load(device: &CudaDevice) -> Result<Self, LogitSamplingKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(LogitSamplingKernelsError::KernelsNotLoaded)
    }

    /// Validates and enqueues deterministic GPU logit sampling on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`LogitSamplingKernelsError`] when buffer validation or kernel launch fails.
    pub fn enqueue_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: SampleLogitRows,
    ) -> Result<(), LogitSamplingKernelsError> {
        arguments.validate().and_then(|()| {
            let split_count = arguments.pass1_split_count();
            let SampleLogitRows {
                logit_rows,
                vocabulary_token_bits,
                row_allowed_bitmasks,
                row_disallowed_token_ids,
                row_configs,
                pass1_partials,
                row_count,
                logit_row_width,
                sampled_records,
            } = arguments;

            let mut logit_rows_ptr = logit_rows.device_pointer;
            let mut vocab_bits_ptr = vocabulary_token_bits.device_pointer;
            let mut row_masks_ptr = row_allowed_bitmasks.device_pointer;
            let mut disallowed_ptr = row_disallowed_token_ids.device_pointer;
            let mut configs_ptr = row_configs.device_pointer;
            let mut partials_ptr = pass1_partials.device_pointer;
            let mut split_count_arg = split_count;
            let mut width_arg = logit_row_width.get();
            let mut sampled_records_ptr = sampled_records.device_pointer;

            if split_count > 1 {
                self.kernels
                    .launch_on_optional_stream(
                        device,
                        Some(stream),
                        PlannedKernelLaunch {
                            kernel: LogitSamplingKernel::SampleLogitRowsSplitPass1,
                            shape: GridAndBlockDimensions {
                                block_count_x: row_count.get(),
                                block_count_y: split_count,
                                threads_per_block: SAMPLING_BLOCK_THREADS,
                            },
                        },
                        &mut [
                            (&raw mut logit_rows_ptr).cast(),
                            (&raw mut vocab_bits_ptr).cast(),
                            (&raw mut row_masks_ptr).cast(),
                            (&raw mut disallowed_ptr).cast(),
                            (&raw mut configs_ptr).cast(),
                            (&raw mut width_arg).cast(),
                            (&raw mut partials_ptr).cast(),
                        ],
                    )
                    .and_then(|()| {
                        self.kernels.launch_on_optional_stream(
                            device,
                            Some(stream),
                            PlannedKernelLaunch {
                                kernel: LogitSamplingKernel::SampleLogitRowsFromPass1,
                                shape: GridAndBlockDimensions {
                                    block_count_x: row_count.get(),
                                    block_count_y: 1,
                                    threads_per_block: SAMPLING_BLOCK_THREADS,
                                },
                            },
                            &mut [
                                (&raw mut logit_rows_ptr).cast(),
                                (&raw mut vocab_bits_ptr).cast(),
                                (&raw mut row_masks_ptr).cast(),
                                (&raw mut disallowed_ptr).cast(),
                                (&raw mut configs_ptr).cast(),
                                (&raw mut partials_ptr).cast(),
                                (&raw mut split_count_arg).cast(),
                                (&raw mut width_arg).cast(),
                                (&raw mut sampled_records_ptr).cast(),
                            ],
                        )
                    })
                    .map_err(LogitSamplingKernelsError::KernelNotRun)
            } else {
                self.kernels
                    .launch_on_optional_stream(
                        device,
                        Some(stream),
                        PlannedKernelLaunch {
                            kernel: LogitSamplingKernel::SampleLogitRows,
                            shape: GridAndBlockDimensions {
                                block_count_x: row_count.get(),
                                block_count_y: 1,
                                threads_per_block: SAMPLING_BLOCK_THREADS,
                            },
                        },
                        &mut [
                            (&raw mut logit_rows_ptr).cast(),
                            (&raw mut vocab_bits_ptr).cast(),
                            (&raw mut row_masks_ptr).cast(),
                            (&raw mut disallowed_ptr).cast(),
                            (&raw mut configs_ptr).cast(),
                            (&raw mut width_arg).cast(),
                            (&raw mut sampled_records_ptr).cast(),
                        ],
                    )
                    .map_err(LogitSamplingKernelsError::KernelNotRun)
            }
        })
    }

    /// # Errors
    ///
    /// Returns [`LogitSamplingKernelsError::KernelsNotUnloaded`] when the CUDA module cannot be unloaded.
    pub fn unload(self, device: &CudaDevice) -> Result<(), LogitSamplingKernelsError> {
        self.kernels
            .unload(device)
            .map_err(LogitSamplingKernelsError::KernelsNotUnloaded)
    }
}
