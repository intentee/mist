use std::iter;
use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_gated_delta_rule_kernels::causal_convolve_channels::CausalConvolveChannels;
use mist_cuda_gated_delta_rule_kernels::convolution_states::ConvolutionStates;
use mist_cuda_gated_delta_rule_kernels::convolve_channels_and_derive_token_gates::ConvolveChannelsAndDeriveTokenGates;
use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use mist_cuda_gated_delta_rule_kernels::delta_rule_states::DeltaRuleStates;
use mist_cuda_gated_delta_rule_kernels::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use mist_cuda_gated_delta_rule_kernels::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::recurrent_state_fragments::RecurrentStateFragments;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_split_mix64::split_mix64::SplitMix64;
use mist_synthetic_safetensors_shard::synthetic_value_source::SyntheticValueSource;

use crate::delta_rule_case_sequence::DeltaRuleCaseSequence;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::token_gate_case::TokenGateCase;
use crate::token_gate_input_placement::TokenGateInputPlacement;
use crate::uploaded_delta_rule_input_case::UploadedDeltaRuleInputCase;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeltaRuleInputCase {
    pub sequences: Vec<DeltaRuleCaseSequence>,
    pub sequence_slot_count: NonZeroU32,
    pub query_key_head_count: NonZeroU32,
    pub value_head_count: NonZeroU32,
    pub key_dimension: NonZeroU32,
    pub value_dimension: NonZeroU32,
    pub convolution_kernel_size: NonZeroU32,
    pub seed: u64,
}

impl DeltaRuleInputCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of dimensions that overflow, of a sequence count that is zero or does not fit `u32`, or of device memory that cannot be allocated or written.
    pub fn uploaded(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
    ) -> Result<UploadedDeltaRuleInputCase, KernelFamiliesTestsError> {
        let mut generator = SplitMix64::new(self.seed);
        let token_count = u32::try_from(self.sequences.len())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(KernelFamiliesTestsError::TokenCountNotNonZeroU32)?;
        let query_key_width = Self::checked_product(self.query_key_head_count, self.key_dimension)?;
        let channel_count = Self::checked_product(self.value_head_count, self.value_dimension)?
            .checked_add(query_key_width.get().saturating_mul(2))
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
        let states = self.uploaded_states(case_device_memory, &mut generator, channel_count)?;
        let fragments =
            self.uploaded_fragment_addresses(case_device_memory, &states, channel_count)?;
        let convolution_and_token_gates = self.uploaded_convolution_and_token_gates(
            case_device_memory,
            &mut generator,
            token_count,
            ConvolutionStates {
                fragments,
                channel_count,
                kernel_size: self.convolution_kernel_size,
            },
        )?;
        let head_normalization_and_chunk_coefficients = self
            .head_normalization_and_chunk_coefficients(
                case_device_memory,
                &convolution_and_token_gates,
                fragments,
            )?;
        let NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
            normalized_queries,
            normalized_keys,
            chunk_coefficients:
                DeltaRuleChunkCoefficients {
                    residual_weights,
                    query_coefficients,
                    decays_to_chunk_end,
                    decays_since_chunk_start,
                },
            ..
        } = head_normalization_and_chunk_coefficients;

        Ok(UploadedDeltaRuleInputCase {
            arguments: DeriveDeltaRuleInputs {
                convolution_and_token_gates,
                head_normalization_and_chunk_coefficients,
            },
            compared_allocations: [
                convolution_and_token_gates.convolution.outputs,
                convolution_and_token_gates.token_gates.token_gates,
                normalized_queries,
                normalized_keys,
                residual_weights,
                query_coefficients,
                decays_to_chunk_end,
                decays_since_chunk_start,
            ]
            .into_iter()
            .map(|region| CudaDeviceAllocation { region })
            .chain([states])
            .collect(),
        })
    }

    fn byte_count(
        token_count: NonZeroU32,
        elements_per_token: NonZeroU32,
        element_byte_count: usize,
    ) -> Result<usize, KernelFamiliesTestsError> {
        usize::try_from(token_count.get())
            .ok()
            .and_then(|tokens| {
                usize::try_from(elements_per_token.get())
                    .ok()
                    .and_then(|elements| tokens.checked_mul(elements))
            })
            .and_then(|elements| elements.checked_mul(element_byte_count))
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
    }

    fn checked_product(
        left: NonZeroU32,
        right: NonZeroU32,
    ) -> Result<NonZeroU32, KernelFamiliesTestsError> {
        left.checked_mul(right)
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
    }

    fn head_normalization_and_chunk_coefficients(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        &ConvolveChannelsAndDeriveTokenGates {
            convolution:
                CausalConvolveChannels {
                    token_count,
                    sequences,
                    states: ConvolutionStates { channel_count, .. },
                    outputs,
                    ..
                },
            token_gates,
        }: &ConvolveChannelsAndDeriveTokenGates,
        fragments: RecurrentStateFragments,
    ) -> Result<NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients, KernelFamiliesTestsError> {
        let query_key_width = Self::checked_product(self.query_key_head_count, self.key_dimension)?;
        let chunk_coefficient_count = Self::checked_product(
            self.value_head_count,
            DeltaRuleChunkCoefficients::tokens_per_chunk(),
        )?;
        let zeroed = |elements_per_token: NonZeroU32, element_byte_count: usize| {
            Self::byte_count(token_count, elements_per_token, element_byte_count)
                .and_then(|byte_count| case_device_memory.uploaded(&vec![0; byte_count]))
                .map(|allocation| *allocation)
        };

        Ok(NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
            query_columns: TokenRowColumns {
                rows: outputs,
                row_column_count: channel_count,
                first_column: 0,
            },
            first_key_column: query_key_width.get(),
            token_gates: token_gates.token_gates,
            token_positions: *case_device_memory.uploaded(
                &self
                    .sequences
                    .iter()
                    .flat_map(|&DeltaRuleCaseSequence { first_position, .. }| {
                        first_position.to_le_bytes()
                    })
                    .collect::<Vec<u8>>(),
            )?,
            token_count,
            sequences,
            chunks: case_device_memory.uploaded_delta_rule_chunks(&self.sequences)?,
            states: DeltaRuleStates {
                fragments: RecurrentStateFragments {
                    first_fragment: 1,
                    ..fragments
                },
                first_open_chunk_rows_fragment: self.value_head_count.get().saturating_add(1),
                first_open_chunk_keys_fragment: self
                    .value_head_count
                    .get()
                    .saturating_mul(2)
                    .saturating_add(1),
                value_head_count: self.value_head_count,
                query_key_head_count: self.query_key_head_count,
                key_dimension: self.key_dimension,
                value_dimension: self.value_dimension,
            },
            normalization: DeltaRuleHeadNormalization {
                epsilon: 1e-6,
                query_scale: 0.25,
            },
            normalized_queries: zeroed(query_key_width, size_of::<u16>())?,
            normalized_keys: zeroed(query_key_width, size_of::<u16>())?,
            chunk_coefficients: DeltaRuleChunkCoefficients {
                residual_weights: zeroed(chunk_coefficient_count, size_of::<f32>())?,
                query_coefficients: zeroed(chunk_coefficient_count, size_of::<f32>())?,
                decays_to_chunk_end: zeroed(chunk_coefficient_count, size_of::<f32>())?,
                decays_since_chunk_start: zeroed(self.value_head_count, size_of::<f32>())?,
            },
            defer_state_update: false,
        })
    }

    fn slot_fragment_byte_counts(&self, channel_count: NonZeroU32) -> Vec<u64> {
        let tokens_per_chunk = u64::from(DeltaRuleChunkCoefficients::tokens_per_chunk().get());
        let float_byte_count = |elements: u64| elements.saturating_mul(4);
        let [kernel_size, channel_count, key_dimension, value_dimension] = [
            self.convolution_kernel_size,
            channel_count,
            self.key_dimension,
            self.value_dimension,
        ]
        .map(|dimension| u64::from(dimension.get()));
        let convolution_byte_count =
            float_byte_count(kernel_size.saturating_sub(1).saturating_mul(channel_count));
        let state_byte_count = float_byte_count(key_dimension.saturating_mul(value_dimension));
        let open_chunk_rows_byte_count = float_byte_count(
            tokens_per_chunk
                .saturating_mul(value_dimension)
                .saturating_add(tokens_per_chunk)
                .saturating_add(tokens_per_chunk.saturating_mul(tokens_per_chunk)),
        );
        let open_chunk_keys_byte_count = tokens_per_chunk
            .saturating_mul(key_dimension)
            .saturating_mul(2);

        iter::once(convolution_byte_count)
            .chain((0..self.value_head_count.get()).map(|_| state_byte_count))
            .chain((0..self.value_head_count.get()).map(|_| open_chunk_rows_byte_count))
            .chain((0..self.query_key_head_count.get()).map(|_| open_chunk_keys_byte_count))
            .collect()
    }

    fn uniform_values(
        generator: &mut SplitMix64,
        row_count: NonZeroU32,
        row_width: NonZeroU32,
        scale: f32,
    ) -> Result<Vec<f32>, KernelFamiliesTestsError> {
        Self::byte_count(row_count, row_width, 1).map(|count| {
            (0..count)
                .map(|_| {
                    generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive() * scale
                })
                .collect()
        })
    }

    fn uploaded_convolution_and_token_gates(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        generator: &mut SplitMix64,
        token_count: NonZeroU32,
        states: ConvolutionStates,
    ) -> Result<ConvolveChannelsAndDeriveTokenGates, KernelFamiliesTestsError> {
        let channel_count = states.channel_count;
        let token_gates = TokenGateCase {
            decay_inputs: Self::uniform_values(generator, token_count, self.value_head_count, 3.0)?,
            beta_inputs: Self::uniform_values(generator, token_count, self.value_head_count, 3.0)?,
            a_logs: Self::uniform_values(generator, NonZeroU32::MIN, self.value_head_count, 1.0)?
                .into_iter()
                .map(f64::from)
                .collect(),
            dt_biases: Self::uniform_values(
                generator,
                NonZeroU32::MIN,
                self.value_head_count,
                0.5,
            )?
            .into_iter()
            .map(f64::from)
            .collect(),
            value_head_count: self.value_head_count,
        }
        .uploaded_derivation(case_device_memory, TokenGateInputPlacement::SeparateRows)?;
        let inputs = case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(
            &Self::uniform_values(generator, token_count, channel_count, 1.0)?,
        ))?;
        let channel_kernels = case_device_memory.uploaded(
            &Self::uniform_values(generator, channel_count, self.convolution_kernel_size, 0.5)?
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let outputs = case_device_memory.uploaded(&vec![
            0;
            Self::byte_count(
                token_count,
                channel_count,
                size_of::<u16>()
            )?
        ])?;

        Ok(ConvolveChannelsAndDeriveTokenGates {
            convolution: CausalConvolveChannels {
                inputs: *inputs,
                channel_kernels: *channel_kernels,
                token_count,
                sequences: case_device_memory.uploaded_slotted_sequences(&self.sequences)?,
                token_chunks: case_device_memory
                    .uploaded_convolution_token_chunks(&self.sequences)?,
                states,
                mid_segment_snapshot_saves: case_device_memory
                    .uploaded_empty_mid_segment_snapshot_saves(
                        &self.sequences,
                        states.fragments.fragments_per_sequence_slot,
                    )?,
                outputs: *outputs,
                defer_state_update: false,
            },
            token_gates,
        })
    }

    fn uploaded_fragment_addresses(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        states: &CudaDeviceAllocation,
        channel_count: NonZeroU32,
    ) -> Result<RecurrentStateFragments, KernelFamiliesTestsError> {
        let slot_fragment_byte_counts = self.slot_fragment_byte_counts(channel_count);
        let slot_byte_count = slot_fragment_byte_counts.iter().sum::<u64>();
        let address_bytes = (0..u64::from(self.sequence_slot_count.get()))
            .flat_map(|slot| {
                slot_fragment_byte_counts.iter().scan(
                    slot.saturating_mul(slot_byte_count),
                    |offset, &byte_count| {
                        let fragment_offset = *offset;

                        *offset = offset.saturating_add(byte_count);

                        Some(fragment_offset)
                    },
                )
            })
            .map(|byte_offset| {
                states
                    .device_pointer
                    .checked_add(byte_offset)
                    .map(u64::to_le_bytes)
                    .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
            })
            .collect::<Result<Vec<[u8; 8]>, KernelFamiliesTestsError>>()?
            .concat();

        Ok(RecurrentStateFragments {
            addresses: *case_device_memory.uploaded(&address_bytes)?,
            sequence_slot_count: self.sequence_slot_count,
            fragments_per_sequence_slot: u32::try_from(slot_fragment_byte_counts.len())
                .ok()
                .and_then(NonZeroU32::new)
                .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?,
            first_fragment: 0,
        })
    }

    fn uploaded_states(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        generator: &mut SplitMix64,
        channel_count: NonZeroU32,
    ) -> Result<CudaDeviceAllocation, KernelFamiliesTestsError> {
        let state_word_count = self
            .slot_fragment_byte_counts(channel_count)
            .iter()
            .sum::<u64>()
            .checked_mul(u64::from(self.sequence_slot_count.get()))
            .and_then(|byte_count| byte_count.checked_div(4))
            .and_then(|word_count| usize::try_from(word_count).ok())
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
        let bf16_values = Bf16Dtype.encode_from_f32(
            &(0..state_word_count)
                .map(|_| {
                    generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive() * 0.5
                })
                .collect::<Vec<f32>>(),
        );

        case_device_memory.uploaded(
            &bf16_values
                .chunks(size_of::<u16>())
                .flat_map(|bf16_bytes| [0, 0].into_iter().chain(bf16_bytes.iter().copied()))
                .collect::<Vec<u8>>(),
        )
    }
}
