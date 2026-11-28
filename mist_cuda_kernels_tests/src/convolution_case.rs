use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernels::causal_convolve_channels::CausalConvolveChannels;
use mist_cuda_kernels::convolution_states::ConvolutionStates;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::state_slot_sequences::StateSlotSequences;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_reference_transformer::convolution_history::ConvolutionHistory;
use mist_reference_transformer::depthwise_causal_convolution::DepthwiseCausalConvolution;
use mist_reference_transformer::silu::silu;

use crate::bf16_rounding::Bf16Rounding;
use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::delta_rule_case_sequence::DeltaRuleCaseSequence;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;

#[derive(Clone, Debug, PartialEq)]
pub struct ConvolutionCase {
    pub inputs: Vec<f32>,
    pub channel_kernels: Vec<f32>,
    pub sequences: Vec<DeltaRuleCaseSequence>,
    pub token_count: NonZeroU32,
    pub state_slot_count: NonZeroU32,
    pub channel_count: NonZeroU32,
    pub kernel_size: NonZeroU32,
}

impl ConvolutionCase {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of a sequence count that is zero or does not fit `u32`, of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_outputs(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
        states: &CudaDeviceAllocation,
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
        let sequence_field = |field: fn(&DeltaRuleCaseSequence) -> u32| -> Vec<u8> {
            self.sequences
                .iter()
                .flat_map(|sequence| field(sequence).to_le_bytes())
                .collect()
        };
        let input_bytes = Bf16Dtype.encode_from_f32(&self.inputs);
        let sequence_count = u32::try_from(self.sequences.len())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(CudaKernelsTestsError::ElementCountNotNonZeroU32)?;
        let inputs = case_device_memory.uploaded(&input_bytes)?;
        let channel_kernels =
            case_device_memory.uploaded(&F32Dtype.encode_from_f32(&self.channel_kernels))?;
        let token_starts = case_device_memory.uploaded(&sequence_field(
            |&DeltaRuleCaseSequence { token_start, .. }| token_start,
        ))?;
        let token_counts = case_device_memory.uploaded(&sequence_field(
            |&DeltaRuleCaseSequence { token_count, .. }| token_count,
        ))?;
        let state_slots = case_device_memory.uploaded(&sequence_field(
            |&DeltaRuleCaseSequence { state_slot, .. }| state_slot,
        ))?;
        let outputs = case_device_memory.allocated(input_bytes.len())?;

        kernels
            .causal_convolve_channels(CausalConvolveChannels {
                inputs: *inputs,
                channel_kernels: *channel_kernels,
                token_count: self.token_count,
                sequences: StateSlotSequences {
                    token_starts: *token_starts,
                    token_counts: *token_counts,
                    state_slots: *state_slots,
                    sequence_count,
                },
                states: ConvolutionStates {
                    states: **states,
                    state_slot_count: self.state_slot_count,
                    channel_count: self.channel_count,
                    kernel_size: self.kernel_size,
                },
                outputs: *outputs,
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)?;

        case_device_memory.downloaded(&outputs, &Bf16Dtype)
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of inputs that are not whole BF16 values, of dimensions that do not fit `usize`, or of a sequence past the inputs.
    pub fn reference_outputs_and_magnitudes(&self) -> Result<[Vec<f64>; 2], CudaKernelsTestsError> {
        let channel_count = usize::try_from(self.channel_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let kernel_size = usize::try_from(self.kernel_size.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let inputs = Bf16Rounding::rounded_values(&self.inputs)?;
        let convolution = DepthwiseCausalConvolution::from_channel_kernels(
            &self
                .channel_kernels
                .iter()
                .map(|&weight| f64::from(weight))
                .collect::<Vec<f64>>(),
            kernel_size,
        );
        let absolute_convolution = DepthwiseCausalConvolution::from_channel_kernels(
            &self
                .channel_kernels
                .iter()
                .map(|weight| f64::from(weight.abs()))
                .collect::<Vec<f64>>(),
            kernel_size,
        );
        let silu_slope_bound: f64 = 1.1;
        let mut outputs = vec![0.0; inputs.len()];
        let mut magnitudes = vec![0.0; inputs.len()];

        for &DeltaRuleCaseSequence {
            token_start,
            token_count,
            ..
        } in &self.sequences
        {
            let mut history = ConvolutionHistory::zeroed(kernel_size, channel_count);
            let mut absolute_history = ConvolutionHistory::zeroed(kernel_size, channel_count);

            for token in token_start..token_start.saturating_add(token_count) {
                let token =
                    usize::try_from(token).map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
                let row = inputs
                    .chunks_exact(channel_count)
                    .nth(token)
                    .ok_or(CudaKernelsTestsError::SlotHeadMissing { slot_head: token })?;
                let sums = convolution.convolve_next_input(&mut history, row);
                let absolute_sums = absolute_convolution.convolve_next_input(
                    &mut absolute_history,
                    &row.iter().map(|value| value.abs()).collect::<Vec<f64>>(),
                );

                let output_row = outputs
                    .chunks_exact_mut(channel_count)
                    .nth(token)
                    .ok_or(CudaKernelsTestsError::SlotHeadMissing { slot_head: token })?;

                output_row
                    .iter_mut()
                    .zip(&sums)
                    .for_each(|(output, sum)| *output = silu(*sum));

                let magnitude_row = magnitudes
                    .chunks_exact_mut(channel_count)
                    .nth(token)
                    .ok_or(CudaKernelsTestsError::SlotHeadMissing { slot_head: token })?;

                magnitude_row
                    .iter_mut()
                    .zip(absolute_sums.iter().zip(&sums))
                    .for_each(|(magnitude, (absolute_sum, sum))| {
                        *magnitude = silu_slope_bound.mul_add(*absolute_sum, silu(*sum).abs());
                    });
            }
        }

        Ok([outputs, magnitudes])
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of a state size that overflows or of states that cannot be placed on the device.
    pub fn zeroed_states(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
    ) -> Result<CudaDeviceAllocation, CudaKernelsTestsError> {
        [
            self.state_slot_count.get(),
            self.kernel_size.get().saturating_sub(1),
            self.channel_count.get(),
        ]
        .into_iter()
        .try_fold(size_of::<f32>(), |byte_count, dimension| {
            usize::try_from(dimension)
                .ok()
                .and_then(|dimension| byte_count.checked_mul(dimension))
        })
        .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)
        .and_then(|byte_count| case_device_memory.uploaded(&vec![0; byte_count]))
    }
}
