use std::ffi::c_void;
use std::ptr;

use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;

use crate::commit_ple_convolution_history::CommitPleConvolutionHistory;
use crate::dequantize_fp8_ngram_rows::DequantizeFp8NgramRows;
use crate::dilated_conv1d_silu_add::DilatedConv1dSiluAdd;
use crate::qwen4_ple_kernel::Qwen4PleKernel;
use crate::qwen4_ple_kernels_error::Qwen4PleKernelsError;
use crate::qwen4_ple_launch::Qwen4PleLaunch;
use crate::signed_sqrt_gate::SignedSqrtGate;

const BLOCK_THREADS: u32 = 256;

#[derive(Debug)]
pub struct Qwen4PleKernels {
    kernels: LoadedCudaKernelFamily<Qwen4PleKernel>,
}

impl Qwen4PleKernels {
    /// Loads all Qwen4 PLE kernels onto `device`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4PleKernelsError::KernelsNotLoaded`] if any cubin fails to load.
    pub fn load(device: &CudaDevice) -> Result<Self, Qwen4PleKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(Qwen4PleKernelsError::KernelsNotLoaded)
    }

    /// Validates buffer arguments and enqueues `launch` on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4PleKernelsError`] on invalid buffers, unsupported conv geometry, or launch failure.
    pub fn launch_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        launch: &Qwen4PleLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4PleKernelsError> {
        match *launch {
            Qwen4PleLaunch::CommitPleConvolutionHistory(arguments) => self
                .launch_commit_ple_convolution_history(device, stream, arguments, dependent_launch),
            Qwen4PleLaunch::DequantizeFp8NgramRows(arguments) => {
                self.launch_dequantize_fp8_ngram_rows(device, stream, arguments, dependent_launch)
            }
            Qwen4PleLaunch::DilatedConv1dSiluAdd(arguments) => {
                self.launch_dilated_conv1d_silu_add(device, stream, arguments, dependent_launch)
            }
            Qwen4PleLaunch::SignedSqrtGate(arguments) => {
                self.launch_signed_sqrt_gate(device, stream, arguments, dependent_launch)
            }
        }
    }

    /// Unloads all loaded Qwen4 PLE kernel modules from `device`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4PleKernelsError::KernelsNotUnloaded`] if unloading fails.
    pub fn unload(self, device: &CudaDevice) -> Result<(), Qwen4PleKernelsError> {
        self.kernels
            .unload(device)
            .map_err(Qwen4PleKernelsError::KernelsNotUnloaded)
    }

    fn launch_commit_ple_convolution_history(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: CommitPleConvolutionHistory,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4PleKernelsError> {
        arguments.validate()?;
        let CommitPleConvolutionHistory {
            conv_input,
            conv_states,
            sequence_slots,
            sequence_token_starts,
            accepted_token_counts,
            channel_count,
            kernel_size,
            dilation,
            sequence_count,
            ..
        } = arguments;
        let mut conv_input_pointer = conv_input.device_pointer;
        let mut conv_states_pointer = conv_states.device_pointer;
        let mut sequence_slots_pointer = sequence_slots.device_pointer;
        let mut sequence_starts_pointer = sequence_token_starts.device_pointer;
        let mut accepted_counts_pointer = accepted_token_counts.device_pointer;
        let mut counts = [
            channel_count.get(),
            kernel_size.get(),
            dilation.get(),
            sequence_count.get(),
        ];
        let [
            channel_count_arg,
            kernel_size_arg,
            dilation_arg,
            sequence_count_arg,
        ] = &mut counts;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();
        let channel_blocks = channel_count.get().div_ceil(BLOCK_THREADS);

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4PleKernel::CommitPleConvolutionHistory,
                shape: GridAndBlockDimensions {
                    block_count_x: channel_blocks,
                    block_count_y: sequence_count.get(),
                    threads_per_block: BLOCK_THREADS,
                },
            },
            &mut [
                (&raw mut conv_input_pointer).cast(),
                (&raw mut conv_states_pointer).cast(),
                (&raw mut sequence_slots_pointer).cast(),
                (&raw mut sequence_starts_pointer).cast(),
                (&raw mut accepted_counts_pointer).cast(),
                ptr::from_mut(channel_count_arg).cast(),
                ptr::from_mut(kernel_size_arg).cast(),
                ptr::from_mut(dilation_arg).cast(),
                ptr::from_mut(sequence_count_arg).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_dequantize_fp8_ngram_rows(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: DequantizeFp8NgramRows,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4PleKernelsError> {
        arguments.validate()?;
        let DequantizeFp8NgramRows {
            fp8_bytes,
            mut weight_scale,
            embedding_dim,
            token_count,
            output_rows,
        } = arguments;
        let mut fp8_pointer = fp8_bytes.device_pointer;
        let mut output_pointer = output_rows.device_pointer;
        let mut counts = [embedding_dim.get(), token_count.get()];
        let [embed_dim_arg, token_count_arg] = &mut counts;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4PleKernel::DequantizeFp8NgramRows,
                shape: GridAndBlockDimensions {
                    block_count_x: token_count.get(),
                    block_count_y: 1,
                    threads_per_block: BLOCK_THREADS,
                },
            },
            &mut [
                (&raw mut fp8_pointer).cast(),
                (&raw mut weight_scale).cast(),
                ptr::from_mut(embed_dim_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                (&raw mut output_pointer).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_dilated_conv1d_silu_add(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: DilatedConv1dSiluAdd,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4PleKernelsError> {
        arguments.validate()?;
        let DilatedConv1dSiluAdd {
            conv_input,
            gated_value,
            conv_weight,
            conv_states,
            sequence_slots,
            sequence_token_starts,
            sequence_token_counts,
            channel_count,
            kernel_size,
            dilation,
            sequence_count,
            residual_hidden_states,
            defer_state_update,
            ..
        } = arguments;
        let mut conv_input_pointer = conv_input.device_pointer;
        let mut gated_value_pointer = gated_value.device_pointer;
        let mut conv_weight_pointer = conv_weight.device_pointer;
        let mut conv_states_pointer = conv_states.device_pointer;
        let mut sequence_slots_pointer = sequence_slots.device_pointer;
        let mut sequence_starts_pointer = sequence_token_starts.device_pointer;
        let mut sequence_counts_pointer = sequence_token_counts.device_pointer;
        let mut hidden_states_pointer = residual_hidden_states.device_pointer;
        let mut counts = [
            channel_count.get(),
            kernel_size.get(),
            dilation.get(),
            sequence_count.get(),
            u32::from(defer_state_update),
        ];
        let [
            channel_count_arg,
            kernel_size_arg,
            dilation_arg,
            sequence_count_arg,
            defer_state_update_arg,
        ] = &mut counts;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();
        let channel_blocks = channel_count.get().div_ceil(BLOCK_THREADS);

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4PleKernel::DilatedConv1dSiluAdd,
                shape: GridAndBlockDimensions {
                    block_count_x: channel_blocks,
                    block_count_y: sequence_count.get(),
                    threads_per_block: BLOCK_THREADS,
                },
            },
            &mut [
                (&raw mut conv_input_pointer).cast(),
                (&raw mut gated_value_pointer).cast(),
                (&raw mut conv_weight_pointer).cast(),
                (&raw mut conv_states_pointer).cast(),
                (&raw mut sequence_slots_pointer).cast(),
                (&raw mut sequence_starts_pointer).cast(),
                (&raw mut sequence_counts_pointer).cast(),
                ptr::from_mut(channel_count_arg).cast(),
                ptr::from_mut(kernel_size_arg).cast(),
                ptr::from_mut(dilation_arg).cast(),
                ptr::from_mut(sequence_count_arg).cast(),
                (&raw mut hidden_states_pointer).cast(),
                ptr::from_mut(defer_state_update_arg).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }

    fn launch_kernel_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        planned: PlannedKernelLaunch<Qwen4PleKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), Qwen4PleKernelsError> {
        self.kernels
            .launch_on_stream(device, stream, planned, kernel_parameters)
            .map_err(Qwen4PleKernelsError::KernelNotRun)
    }

    fn launch_signed_sqrt_gate(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: SignedSqrtGate,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4PleKernelsError> {
        let total_pairs = arguments.validate()?;
        let SignedSqrtGate {
            normed_keys,
            normed_queries,
            value_rows,
            stream_count,
            hidden_size,
            token_count,
            gated_value_output,
        } = arguments;
        let mut key_pointer = normed_keys.device_pointer;
        let mut query_pointer = normed_queries.device_pointer;
        let mut value_pointer = value_rows.device_pointer;
        let mut output_pointer = gated_value_output.device_pointer;
        let mut counts = [stream_count.get(), hidden_size.get(), token_count.get()];
        let [stream_count_arg, hidden_size_arg, token_count_arg] = &mut counts;
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4PleKernel::SignedSqrtGate,
                shape: GridAndBlockDimensions {
                    block_count_x: total_pairs,
                    block_count_y: 1,
                    threads_per_block: BLOCK_THREADS,
                },
            },
            &mut [
                (&raw mut key_pointer).cast(),
                (&raw mut query_pointer).cast(),
                (&raw mut value_pointer).cast(),
                ptr::from_mut(stream_count_arg).cast(),
                ptr::from_mut(hidden_size_arg).cast(),
                ptr::from_mut(token_count_arg).cast(),
                (&raw mut output_pointer).cast(),
                (&raw mut dependent_launch_arg).cast(),
            ],
        )
    }
}
