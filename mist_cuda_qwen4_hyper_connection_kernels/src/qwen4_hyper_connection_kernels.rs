use std::ffi::c_void;
use std::ptr;

use mist_batch_dimension_expressions::dependent_launch::DependentLaunch;
use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;

use crate::expand_hyper_streams::ExpandHyperStreams;
use crate::grouped_zero_centered_rms_norm_rows::GroupedZeroCenteredRmsNormRows;
use crate::hyper_stream_inject::HyperStreamInject;
use crate::hyper_stream_mix::HyperStreamMix;
use crate::qwen4_hyper_connection_kernel::Qwen4HyperConnectionKernel;
use crate::qwen4_hyper_connection_kernels_error::Qwen4HyperConnectionKernelsError;
use crate::qwen4_hyper_connection_launch::Qwen4HyperConnectionLaunch;
use crate::scale_then_silu_rows::ScaleThenSiluRows;

const BLOCK_THREADS: u32 = 256;

#[derive(Debug)]
pub struct Qwen4HyperConnectionKernels {
    kernels: LoadedCudaKernelFamily<Qwen4HyperConnectionKernel>,
}

impl Qwen4HyperConnectionKernels {
    /// Loads all Qwen4 hyper-connection kernels onto `device`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4HyperConnectionKernelsError::KernelsNotLoaded`] if any cubin fails to load.
    pub fn load(device: &CudaDevice) -> Result<Self, Qwen4HyperConnectionKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(Qwen4HyperConnectionKernelsError::KernelsNotLoaded)
    }

    /// Validates buffer arguments and enqueues `launch` on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4HyperConnectionKernelsError`] on invalid buffers, grid overflow, or launch failure.
    pub fn launch_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        launch: &Qwen4HyperConnectionLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4HyperConnectionKernelsError> {
        match *launch {
            Qwen4HyperConnectionLaunch::ExpandHyperStreams(arguments) => {
                self.launch_expand_hyper_streams(device, stream, arguments, dependent_launch)
            }
            Qwen4HyperConnectionLaunch::GroupedZeroCenteredRmsNormRows(arguments) => self
                .launch_grouped_zero_centered_rms_norm_rows(
                    device,
                    stream,
                    arguments,
                    dependent_launch,
                ),
            Qwen4HyperConnectionLaunch::HyperStreamInject(arguments) => {
                self.launch_hyper_stream_inject(device, stream, arguments, dependent_launch)
            }
            Qwen4HyperConnectionLaunch::HyperStreamMix(arguments) => {
                self.launch_hyper_stream_mix(device, stream, arguments, dependent_launch)
            }
            Qwen4HyperConnectionLaunch::ScaleThenSiluRows(arguments) => {
                self.launch_scale_then_silu_rows(device, stream, arguments, dependent_launch)
            }
        }
    }

    /// Unloads all loaded Qwen4 hyper-connection kernel modules from `device`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4HyperConnectionKernelsError::KernelsNotUnloaded`] if unloading fails.
    pub fn unload(self, device: &CudaDevice) -> Result<(), Qwen4HyperConnectionKernelsError> {
        self.kernels
            .unload(device)
            .map_err(Qwen4HyperConnectionKernelsError::KernelsNotUnloaded)
    }

    fn launch_expand_hyper_streams(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: ExpandHyperStreams,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4HyperConnectionKernelsError> {
        arguments.validate()?;
        let ExpandHyperStreams {
            input_rows,
            stream_count,
            hidden_size,
            token_count,
            output_rows,
        } = arguments;
        let mut input_pointer = input_rows.device_pointer;
        let mut output_pointer = output_rows.device_pointer;
        let mut counts = [stream_count.get(), hidden_size.get(), token_count.get()];
        let [stream_count_arg, hidden_size_arg, token_count_arg] = &mut counts;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4HyperConnectionKernel::ExpandHyperStreams,
                shape: GridAndBlockDimensions {
                    block_count_x: token_count.get(),
                    block_count_y: 1,
                    threads_per_block: BLOCK_THREADS,
                },
            },
            &mut [
                (&raw mut input_pointer).cast(),
                ptr::from_mut(stream_count_arg).cast(),
                ptr::from_mut(hidden_size_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                (&raw mut output_pointer).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_grouped_zero_centered_rms_norm_rows(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: GroupedZeroCenteredRmsNormRows,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4HyperConnectionKernelsError> {
        let total_groups = arguments.validate()?;
        let GroupedZeroCenteredRmsNormRows {
            input_rows,
            unit_offset_weight,
            mut epsilon,
            group_count,
            group_size,
            token_count,
            output_rows,
        } = arguments;
        let mut input_pointer = input_rows.device_pointer;
        let mut weight_pointer = unit_offset_weight.device_pointer;
        let mut output_pointer = output_rows.device_pointer;
        let mut counts = [group_count.get(), group_size.get(), token_count.get()];
        let [group_count_arg, group_size_arg, token_count_arg] = &mut counts;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4HyperConnectionKernel::GroupedZeroCenteredRmsNormRows,
                shape: GridAndBlockDimensions {
                    block_count_x: total_groups,
                    block_count_y: 1,
                    threads_per_block: BLOCK_THREADS,
                },
            },
            &mut [
                (&raw mut input_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut epsilon).cast(),
                ptr::from_mut(group_count_arg).cast(),
                ptr::from_mut(group_size_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                (&raw mut output_pointer).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_hyper_stream_inject(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: HyperStreamInject,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4HyperConnectionKernelsError> {
        arguments.validate()?;
        let HyperStreamInject {
            input_streams,
            block_output,
            inject_logits,
            stream_count,
            hidden_size,
            token_count,
            output_streams,
        } = arguments;
        let mut input_streams_pointer = input_streams.device_pointer;
        let mut block_output_pointer = block_output.device_pointer;
        let mut inject_logits_pointer = inject_logits.device_pointer;
        let mut output_streams_pointer = output_streams.device_pointer;
        let mut counts = [stream_count.get(), hidden_size.get(), token_count.get()];
        let [stream_count_arg, hidden_size_arg, token_count_arg] = &mut counts;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4HyperConnectionKernel::HyperStreamInject,
                shape: GridAndBlockDimensions {
                    block_count_x: token_count.get(),
                    block_count_y: 1,
                    threads_per_block: BLOCK_THREADS,
                },
            },
            &mut [
                (&raw mut input_streams_pointer).cast(),
                (&raw mut block_output_pointer).cast(),
                (&raw mut inject_logits_pointer).cast(),
                ptr::from_mut(stream_count_arg).cast(),
                ptr::from_mut(hidden_size_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                (&raw mut output_streams_pointer).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_hyper_stream_mix(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: HyperStreamMix,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4HyperConnectionKernelsError> {
        arguments.validate()?;
        let HyperStreamMix {
            mix_logits,
            normed_streams,
            stream_count,
            hidden_size,
            token_count,
            mixed_output,
        } = arguments;
        let mut mix_logits_pointer = mix_logits.device_pointer;
        let mut normed_streams_pointer = normed_streams.device_pointer;
        let mut mixed_output_pointer = mixed_output.device_pointer;
        let mut counts = [stream_count.get(), hidden_size.get(), token_count.get()];
        let [stream_count_arg, hidden_size_arg, token_count_arg] = &mut counts;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4HyperConnectionKernel::HyperStreamMix,
                shape: GridAndBlockDimensions {
                    block_count_x: token_count.get(),
                    block_count_y: 1,
                    threads_per_block: BLOCK_THREADS,
                },
            },
            &mut [
                (&raw mut mix_logits_pointer).cast(),
                (&raw mut normed_streams_pointer).cast(),
                ptr::from_mut(stream_count_arg).cast(),
                ptr::from_mut(hidden_size_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                (&raw mut mixed_output_pointer).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_kernel_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        planned: PlannedKernelLaunch<Qwen4HyperConnectionKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), Qwen4HyperConnectionKernelsError> {
        self.kernels
            .launch_on_stream(device, stream, planned, kernel_parameters)
            .map_err(Qwen4HyperConnectionKernelsError::KernelNotRun)
    }

    fn launch_scale_then_silu_rows(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: ScaleThenSiluRows,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4HyperConnectionKernelsError> {
        arguments.validate()?;
        let ScaleThenSiluRows {
            input_rows,
            mut scale_factor,
            column_count,
            token_count,
            output_rows,
        } = arguments;
        let mut input_pointer = input_rows.device_pointer;
        let mut output_pointer = output_rows.device_pointer;
        let mut counts = [column_count.get(), token_count.get()];
        let [column_count_arg, token_count_arg] = &mut counts;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4HyperConnectionKernel::ScaleThenSiluRows,
                shape: GridAndBlockDimensions {
                    block_count_x: token_count.get(),
                    block_count_y: 1,
                    threads_per_block: BLOCK_THREADS,
                },
            },
            &mut [
                (&raw mut input_pointer).cast(),
                (&raw mut scale_factor).cast(),
                ptr::from_mut(column_count_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                (&raw mut output_pointer).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }
}
