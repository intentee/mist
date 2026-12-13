use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_gated_delta_rule_kernels::causal_convolve_channels::CausalConvolveChannels;
use mist_cuda_gated_delta_rule_kernels::convolution_states::ConvolutionStates;
use mist_cuda_gated_delta_rule_kernels::convolve_channels_and_derive_token_gates::ConvolveChannelsAndDeriveTokenGates;
use mist_cuda_gated_delta_rule_kernels::mid_segment_snapshot_saves::MidSegmentSnapshotSaves;
use mist_cuda_gated_delta_rule_kernels::recurrent_state_fragments::RecurrentStateFragments;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_f64_transformer::convolution_history::ConvolutionHistory;
use mist_f64_transformer::depthwise_causal_convolution::DepthwiseCausalConvolution;
use mist_f64_transformer::silu::silu;

use crate::bf16_rounding::Bf16Rounding;
use crate::delta_rule_case_sequence::DeltaRuleCaseSequence;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::token_gate_case::TokenGateCase;
use crate::token_gate_input_placement::TokenGateInputPlacement;

#[derive(Clone, Debug, PartialEq)]
pub struct ConvolutionCase {
    pub inputs: Vec<f32>,
    pub channel_kernels: Vec<f32>,
    pub sequences: Vec<DeltaRuleCaseSequence>,
    pub token_count: NonZeroU32,
    pub sequence_slot_count: NonZeroU32,
    pub channel_count: NonZeroU32,
    pub kernel_size: NonZeroU32,
}

impl ConvolutionCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a channel count that overflows `usize`.
    pub fn zeroed_with_one_channel(
        token_count: NonZeroU32,
        sequences: Vec<DeltaRuleCaseSequence>,
        sequence_slot_count: NonZeroU32,
    ) -> Result<Self, KernelFamiliesTestsError> {
        let kernel_size = NonZeroU32::MIN.saturating_add(1);

        Ok(Self {
            inputs: vec![
                0.0;
                usize::try_from(token_count.get())
                    .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?
            ],
            channel_kernels: vec![
                0.0;
                usize::try_from(kernel_size.get())
                    .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?
            ],
            sequences,
            token_count,
            sequence_slot_count,
            channel_count: NonZeroU32::MIN,
            kernel_size,
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a sequence count that is zero or does not fit `u32`, of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_outputs(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
        states: &CudaDeviceAllocation,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        case_device_memory
            .uploaded_empty_mid_segment_snapshot_saves(&self.sequences, NonZeroU32::MIN)
            .and_then(|mid_segment_snapshot_saves| {
                self.kernel_outputs_saving_mid_segment_snapshots(
                    case_device_memory,
                    kernels,
                    states,
                    mid_segment_snapshot_saves,
                )
            })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a sequence count that is zero or does not fit `u32`, of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_outputs_saving_mid_segment_snapshots(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
        states: &CudaDeviceAllocation,
        mid_segment_snapshot_saves: MidSegmentSnapshotSaves,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let convolution = self.uploaded_convolution_saving_mid_segment_snapshots(
            case_device_memory,
            states,
            mid_segment_snapshot_saves,
        )?;
        let token_gates = TokenGateCase::zeroed(self.token_count, NonZeroU32::MIN)?
            .uploaded_derivation(case_device_memory, TokenGateInputPlacement::SeparateRows)?;

        kernels
            .gated_delta_rule()
            .convolve_channels_and_derive_token_gates(
                kernels.device(),
                &ConvolveChannelsAndDeriveTokenGates {
                    convolution,
                    token_gates,
                },
            )
            .map_err(KernelFamiliesTestsError::GatedDeltaRuleKernelNotRun)?;

        case_device_memory.downloaded(
            &CudaDeviceAllocation {
                region: convolution.outputs,
            },
            &Bf16Dtype,
        )
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of inputs that are not whole BF16 values, of dimensions that do not fit `usize`, or of a sequence past the inputs.
    pub fn reference_outputs_and_magnitudes(
        &self,
    ) -> Result<[Vec<f64>; 2], KernelFamiliesTestsError> {
        let channel_count = usize::try_from(self.channel_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let kernel_size = usize::try_from(self.kernel_size.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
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
                let token = usize::try_from(token)
                    .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
                let row = inputs
                    .chunks_exact(channel_count)
                    .nth(token)
                    .ok_or(KernelFamiliesTestsError::SlotHeadMissing { slot_head: token })?;
                let sums = convolution.convolve_next_input(&mut history, row);
                let absolute_sums = absolute_convolution.convolve_next_input(
                    &mut absolute_history,
                    &row.iter().map(|value| value.abs()).collect::<Vec<f64>>(),
                );

                let output_row = outputs
                    .chunks_exact_mut(channel_count)
                    .nth(token)
                    .ok_or(KernelFamiliesTestsError::SlotHeadMissing { slot_head: token })?;

                output_row
                    .iter_mut()
                    .zip(&sums)
                    .for_each(|(output, sum)| *output = silu(*sum));

                let magnitude_row = magnitudes
                    .chunks_exact_mut(channel_count)
                    .nth(token)
                    .ok_or(KernelFamiliesTestsError::SlotHeadMissing { slot_head: token })?;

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
    /// Returns the [`KernelFamiliesTestsError`] of a sequence count that is zero or does not fit `u32`, or of device memory that cannot be allocated or written.
    pub fn uploaded_convolution(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        states: &CudaDeviceAllocation,
    ) -> Result<CausalConvolveChannels, KernelFamiliesTestsError> {
        case_device_memory
            .uploaded_empty_mid_segment_snapshot_saves(&self.sequences, NonZeroU32::MIN)
            .and_then(|mid_segment_snapshot_saves| {
                self.uploaded_convolution_saving_mid_segment_snapshots(
                    case_device_memory,
                    states,
                    mid_segment_snapshot_saves,
                )
            })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a sequence count that is zero or does not fit `u32`, or of device memory that cannot be allocated or written.
    pub fn uploaded_convolution_saving_mid_segment_snapshots(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        states: &CudaDeviceAllocation,
        mid_segment_snapshot_saves: MidSegmentSnapshotSaves,
    ) -> Result<CausalConvolveChannels, KernelFamiliesTestsError> {
        let input_bytes = Bf16Dtype.encode_from_f32(&self.inputs);
        let inputs = case_device_memory.uploaded(&input_bytes)?;
        let channel_kernels =
            case_device_memory.uploaded(&F32Dtype.encode_from_f32(&self.channel_kernels))?;
        let sequences = case_device_memory.uploaded_slotted_sequences(&self.sequences)?;
        let outputs = case_device_memory.allocated(input_bytes.len())?;

        Ok(CausalConvolveChannels {
            inputs: *inputs,
            channel_kernels: *channel_kernels,
            token_count: self.token_count,
            sequences,
            token_chunks: case_device_memory.uploaded_convolution_token_chunks(&self.sequences)?,
            states: ConvolutionStates {
                fragments: self.uploaded_state_fragments(case_device_memory, states)?,
                channel_count: self.channel_count,
                kernel_size: self.kernel_size,
            },
            mid_segment_snapshot_saves,
            outputs: *outputs,
            defer_state_update: false,
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a state size or fragment address that overflows, or of device memory that cannot be allocated or written.
    pub fn uploaded_state_fragments(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        states: &CudaDeviceAllocation,
    ) -> Result<RecurrentStateFragments, KernelFamiliesTestsError> {
        self.state_byte_count_per_sequence_slot()
            .and_then(|state_byte_count| {
                case_device_memory.uploaded_contiguous_recurrent_state_fragments(
                    states,
                    self.sequence_slot_count,
                    NonZeroU32::MIN,
                    state_byte_count,
                )
            })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a state size that overflows or of states that cannot be placed on the device.
    pub fn zeroed_states(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
    ) -> Result<CudaDeviceAllocation, KernelFamiliesTestsError> {
        self.state_byte_count_per_sequence_slot()
            .and_then(|byte_count| {
                usize::try_from(self.sequence_slot_count.get())
                    .ok()
                    .and_then(|sequence_slot_count| byte_count.checked_mul(sequence_slot_count))
                    .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
            })
            .and_then(|byte_count| case_device_memory.uploaded(&vec![0; byte_count]))
    }

    fn state_byte_count_per_sequence_slot(&self) -> Result<usize, KernelFamiliesTestsError> {
        [
            self.kernel_size.get().saturating_sub(1),
            self.channel_count.get(),
        ]
        .into_iter()
        .try_fold(size_of::<f32>(), |byte_count, dimension| {
            usize::try_from(dimension)
                .ok()
                .and_then(|dimension| byte_count.checked_mul(dimension))
        })
        .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
    }
}
