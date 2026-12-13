use std::ffi::c_void;
use std::ptr;

use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;

use crate::advance_mtp_chain_step::AdvanceMtpChainStep;
use crate::constants::MTP_CHAIN_BLOCK_THREADS;
use crate::gather_slot_hyper_states::GatherSlotHyperStates;
use crate::qwen4_mtp_chain_kernel::Qwen4MtpChainKernel;
use crate::qwen4_mtp_chain_kernels_error::Qwen4MtpChainKernelsError;

#[derive(Debug)]
pub struct Qwen4MtpChainKernels {
    kernels: LoadedCudaKernelFamily<Qwen4MtpChainKernel>,
}

impl Qwen4MtpChainKernels {
    /// Loads all Qwen4 MTP chain kernels onto `device`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4MtpChainKernelsError::KernelsNotLoaded`] if any cubin fails to load.
    pub fn load(device: &CudaDevice) -> Result<Self, Qwen4MtpChainKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(Qwen4MtpChainKernelsError::KernelsNotLoaded)
    }

    /// Validates buffer arguments and enqueues `AdvanceMtpChainStep` on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4MtpChainKernelsError`] on invalid buffers or launch failure.
    pub fn enqueue_advance_mtp_chain_step_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: &AdvanceMtpChainStep,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4MtpChainKernelsError> {
        arguments.validate()?;
        let &AdvanceMtpChainStep {
            sampled_logit_records,
            chain_sampled_records,
            input_hyper_states,
            output_hyper_states,
            committed_qsa_tail,
            scratch_qsa_tail,
            sequence_slots,
            sequence_page_table_offsets,
            sequence_token_starts,
            sequence_token_counts,
            sequence_past_lengths,
            token_ids,
            token_positions,
            token_page_table_offsets,
            readout_row_indices,
            single_use_token_ids,
            sampling_row_configs,
            bucket_sequence_count,
            slot_count,
            dummy_slot,
            vocabulary_size,
            hyper_row_u32_words,
            input_hyper_row_count,
            qsa_tail_slot_u32_words,
            step_index,
            advance_for_next_step,
            copy_qsa_tail_from_committed,
        } = arguments;

        let mut ptrs = [
            sampled_logit_records.device_pointer,
            chain_sampled_records.device_pointer,
            input_hyper_states.device_pointer,
            output_hyper_states.device_pointer,
            committed_qsa_tail.device_pointer,
            scratch_qsa_tail.device_pointer,
            sequence_slots.device_pointer,
            sequence_page_table_offsets.device_pointer,
            sequence_token_starts.device_pointer,
            sequence_token_counts.device_pointer,
            sequence_past_lengths.device_pointer,
            token_ids.device_pointer,
            token_positions.device_pointer,
            token_page_table_offsets.device_pointer,
            readout_row_indices.device_pointer,
            single_use_token_ids.device_pointer,
            sampling_row_configs.device_pointer,
        ];
        let mut scalars = [
            bucket_sequence_count.get(),
            slot_count.get(),
            dummy_slot,
            vocabulary_size.get(),
            hyper_row_u32_words.get(),
            input_hyper_row_count.get(),
            qsa_tail_slot_u32_words.get(),
            step_index,
            u32::from(advance_for_next_step),
            u32::from(copy_qsa_tail_from_committed),
        ];
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();
        let mut kernel_parameters: [*mut c_void; 28] = [ptr::null_mut(); 28];
        for (dst, src) in kernel_parameters.iter_mut().zip(&mut ptrs) {
            *dst = ptr::from_mut(src).cast();
        }
        for (dst, src) in kernel_parameters
            .iter_mut()
            .skip(ptrs.len())
            .zip(&mut scalars)
        {
            *dst = ptr::from_mut(src).cast();
        }
        kernel_parameters.last_mut().into_iter().for_each(|last| {
            *last = (&raw mut dependent_launch_arg).cast();
        });

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4MtpChainKernel::AdvanceChainStep,
                shape: GridAndBlockDimensions {
                    block_count_x: bucket_sequence_count.get(),
                    block_count_y: 1,
                    threads_per_block: MTP_CHAIN_BLOCK_THREADS,
                },
            },
            &mut kernel_parameters,
        )
    }

    /// Validates buffer arguments and enqueues `GatherSlotHyperStates` on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4MtpChainKernelsError`] on invalid buffers or launch failure.
    pub fn enqueue_gather_slot_hyper_states_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: &GatherSlotHyperStates,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4MtpChainKernelsError> {
        arguments.validate()?;
        let &GatherSlotHyperStates {
            slot_hyper_states,
            sequence_slots,
            sequence_token_starts,
            sequence_token_counts,
            output_hyper_states,
            sequence_count,
            slot_count,
            dummy_slot,
            slot_stride_rows,
            hyper_row_u32_words,
            output_hyper_row_count,
        } = arguments;

        let mut ptrs = [
            slot_hyper_states.device_pointer,
            sequence_slots.device_pointer,
            sequence_token_starts.device_pointer,
            sequence_token_counts.device_pointer,
            output_hyper_states.device_pointer,
        ];
        let mut scalars = [
            sequence_count.get(),
            slot_count.get(),
            dummy_slot,
            slot_stride_rows.get(),
            hyper_row_u32_words.get(),
            output_hyper_row_count.get(),
        ];
        let mut dependent_launch_arg = dependent_launch.kernel_parameter();
        let mut kernel_parameters: [*mut c_void; 12] = [ptr::null_mut(); 12];
        for (dst, src) in kernel_parameters.iter_mut().zip(&mut ptrs) {
            *dst = ptr::from_mut(src).cast();
        }
        for (dst, src) in kernel_parameters
            .iter_mut()
            .skip(ptrs.len())
            .zip(&mut scalars)
        {
            *dst = ptr::from_mut(src).cast();
        }
        kernel_parameters.last_mut().into_iter().for_each(|last| {
            *last = (&raw mut dependent_launch_arg).cast();
        });

        self.launch_kernel_on_stream(
            device,
            stream,
            PlannedKernelLaunch {
                kernel: Qwen4MtpChainKernel::GatherSlotHyperStates,
                shape: GridAndBlockDimensions {
                    block_count_x: sequence_count.get(),
                    block_count_y: 1,
                    threads_per_block: MTP_CHAIN_BLOCK_THREADS,
                },
            },
            &mut kernel_parameters,
        )
    }

    /// Unloads all loaded Qwen4 MTP chain kernel modules from `device`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4MtpChainKernelsError::KernelsNotUnloaded`] if unloading fails.
    pub fn unload(self, device: &CudaDevice) -> Result<(), Qwen4MtpChainKernelsError> {
        self.kernels
            .unload(device)
            .map_err(Qwen4MtpChainKernelsError::KernelsNotUnloaded)
    }

    fn launch_kernel_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        planned: PlannedKernelLaunch<Qwen4MtpChainKernel>,
        parameters: &mut [*mut c_void],
    ) -> Result<(), Qwen4MtpChainKernelsError> {
        self.kernels
            .launch_on_stream(device, stream, planned, parameters)
            .map_err(Qwen4MtpChainKernelsError::KernelNotRun)
    }
}
