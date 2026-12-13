use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::constants::THREADS_PER_WARP;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_gated_delta_rule_kernels::convolve_channels_and_derive_token_gates::ConvolveChannelsAndDeriveTokenGates;
use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use mist_cuda_gated_delta_rule_kernels::delta_rule_states::DeltaRuleStates;
use mist_cuda_gated_delta_rule_kernels::delta_rule_token_inputs::DeltaRuleTokenInputs;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_heads::GatedDeltaRuleHeads;
use mist_cuda_gated_delta_rule_kernels::mid_segment_snapshot_saves::MidSegmentSnapshotSaves;
use mist_cuda_gated_delta_rule_kernels::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::recurrent_state_fragments::RecurrentStateFragments;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;

use crate::bf16_rounding::Bf16Rounding;
use crate::convolution_case::ConvolutionCase;
use crate::delta_rule_case_sequence::DeltaRuleCaseSequence;
use crate::delta_rule_case_states::DeltaRuleCaseStates;
use crate::delta_rule_kernel_results::DeltaRuleKernelResults;
use crate::delta_rule_reference::DeltaRuleReference;
use crate::delta_rule_replay::DeltaRuleReplay;
use crate::delta_rule_replay_token::DeltaRuleReplayToken;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::rounding_error_bound::RoundingErrorBound;
use crate::split_bf16_mma_dot_rounding::SplitBf16MmaDotRounding;
use crate::token_gate_case::TokenGateCase;
use crate::token_gate_input_placement::TokenGateInputPlacement;
use crate::value_with_error_bound::ValueWithErrorBound;

#[derive(Clone, Debug, PartialEq)]
pub struct GatedDeltaRuleCase {
    pub queries: Vec<f32>,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub token_gates: TokenGateCase,
    pub normalization: DeltaRuleHeadNormalization,
    pub sequences: Vec<DeltaRuleCaseSequence>,
    pub token_count: NonZeroU32,
    pub sequence_slot_count: NonZeroU32,
    pub query_key_head_count: NonZeroU32,
    pub key_dimension: NonZeroU32,
    pub value_dimension: NonZeroU32,
}

impl GatedDeltaRuleCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of operands that are not whole BF16 values, of dimensions that do not fit `usize`, or of a token or head past the operands.
    pub fn normalized_query_key_reference(
        &self,
    ) -> Result<DeltaRuleReference, KernelFamiliesTestsError> {
        let key_dimension = Self::usize_of(self.key_dimension)?;
        let roundings_after_the_sum_of_squares = [
            "epsilon conversion",
            "epsilon sum",
            "square root",
            "reciprocal",
            "product with the inverse norm",
            "scale conversion",
            "scale product",
        ]
        .len();
        let relative_tolerance = RoundingErrorBound {
            rounded_operation_count: self
                .key_dimension
                .get()
                .checked_div(THREADS_PER_WARP)
                .and_then(|lane_elements| lane_elements.checked_add(THREADS_PER_WARP.ilog2()))
                .zip(u32::try_from(roundings_after_the_sum_of_squares).ok())
                .and_then(|(sum_of_squares, after)| sum_of_squares.checked_add(after))
                .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?,
        }
        .bf16_result_relative_tolerance();
        let normalized = |rows: &[f64], scale: f64| -> Vec<f64> {
            rows.chunks(key_dimension)
                .flat_map(|head| {
                    let inverse_norm = 1.0
                        / head
                            .iter()
                            .fold(self.normalization.epsilon, |sum, element| {
                                element.mul_add(*element, sum)
                            })
                            .sqrt();

                    head.iter()
                        .map(move |element| element * inverse_norm * scale)
                        .collect::<Vec<f64>>()
                })
                .collect()
        };
        let outputs: Vec<f64> = normalized(
            &Bf16Rounding::rounded_values(&self.queries)?,
            self.normalization.query_scale,
        )
        .into_iter()
        .chain(normalized(&Bf16Rounding::rounded_values(&self.keys)?, 1.0))
        .collect();

        Ok(DeltaRuleReference {
            tolerances: outputs
                .iter()
                .map(|output| relative_tolerance * output.abs())
                .collect(),
            outputs,
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of operands that are not whole BF16 values, of dimensions that do not fit `usize`, of a sequence token or head past the operands, or of arithmetic that overflows.
    pub fn recurrence_reference(
        &self,
        run: &DeltaRuleKernelResults,
    ) -> Result<DeltaRuleReference, KernelFamiliesTestsError> {
        let value_head_count = Self::usize_of(self.token_gates.value_head_count)?;
        let value_dimension = Self::usize_of(self.value_dimension)?;
        let values = Bf16Rounding::rounded_values(&self.values)?;
        let replay = DeltaRuleReplay {
            tokens_per_chunk: DeltaRuleChunkCoefficients::tokens_per_chunk(),
            key_dot_rounding_depth: self.key_dimension.get(),
            state_projection_dot_rounding: self.state_projection_dot_rounding()?,
            value_dimension,
        };
        let bf16_unit_roundoff = RoundingErrorBound::bf16_unit_roundoff();
        let mut outputs = vec![0.0; values.len()];
        let mut tolerances = vec![0.0; values.len()];

        for sequence in &self.sequences {
            for head in 0..value_head_count {
                let tokens = self.replay_tokens(sequence, head, run, &values)?;
                let chunked = replay.chunked_outputs(&tokens);
                let recurrent = replay.recurrent_outputs(&tokens);

                for ((token, chunked_token), recurrent_token) in
                    (sequence.token_start..).zip(&chunked).zip(&recurrent)
                {
                    let first_output = usize::try_from(token)
                        .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?
                        .checked_mul(value_head_count)
                        .and_then(|row| row.checked_add(head))
                        .and_then(|row| row.checked_mul(value_dimension))
                        .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;

                    for (column, (chunked_output, recurrent_output)) in
                        chunked_token.iter().zip(recurrent_token).enumerate()
                    {
                        let index = first_output
                            .checked_add(column)
                            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
                        let arithmetic_error =
                            chunked_output.error_bound + recurrent_output.error_bound;

                        outputs
                            .get_mut(index)
                            .zip(tolerances.get_mut(index))
                            .map(|(output, tolerance)| {
                                *output = recurrent_output.value;
                                *tolerance = bf16_unit_roundoff.mul_add(
                                    recurrent_output.value.abs() + arithmetic_error,
                                    arithmetic_error,
                                );
                            })
                            .ok_or(KernelFamiliesTestsError::SlotHeadMissing {
                                slot_head: index,
                            })?;
                    }
                }
            }
        }

        Ok(DeltaRuleReference {
            outputs,
            tolerances,
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a sequence count that is zero or does not fit `u32`, of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn run_kernels(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
        states: &DeltaRuleCaseStates,
    ) -> Result<DeltaRuleKernelResults, KernelFamiliesTestsError> {
        case_device_memory
            .uploaded_empty_mid_segment_snapshot_saves(
                &self.sequences,
                states.fragments.fragments_per_sequence_slot,
            )
            .and_then(|mid_segment_snapshot_saves| {
                self.run_kernels_saving_mid_segment_snapshots(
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
    pub fn run_kernels_saving_mid_segment_snapshots(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
        &DeltaRuleCaseStates {
            fragments,
            first_open_chunk_rows_fragment,
            first_open_chunk_keys_fragment,
            ..
        }: &DeltaRuleCaseStates,
        mid_segment_snapshot_saves: MidSegmentSnapshotSaves,
    ) -> Result<DeltaRuleKernelResults, KernelFamiliesTestsError> {
        let value_head_count = self.token_gates.value_head_count;
        let query_or_key_width = self
            .query_key_head_count
            .checked_mul(self.key_dimension)
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
        let value_width = value_head_count
            .checked_mul(self.value_dimension)
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
        let first_value_column = query_or_key_width
            .checked_add(query_or_key_width.get())
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
        let row_column_count = first_value_column
            .checked_add(value_width.get())
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
        let query_key_value_rows =
            case_device_memory
                .uploaded(&Bf16Dtype.encode_from_f32(
                    &self.query_key_value_rows(query_or_key_width, value_width)?,
                ))?;
        let token_positions = case_device_memory.uploaded(&self.token_position_bytes()?)?;
        let token_gates = self.derived_token_gates(case_device_memory, kernels)?;
        let normalized_queries =
            case_device_memory.allocated(self.element_byte_count(query_or_key_width, 2)?)?;
        let normalized_keys =
            case_device_memory.allocated(self.element_byte_count(query_or_key_width, 2)?)?;
        let chunk_coefficients = self.allocated_chunk_coefficients(case_device_memory)?;
        let outputs = case_device_memory.allocated(self.element_byte_count(value_width, 2)?)?;
        let sequences = case_device_memory.uploaded_slotted_sequences(&self.sequences)?;
        let delta_rule_states = DeltaRuleStates {
            fragments,
            first_open_chunk_rows_fragment,
            first_open_chunk_keys_fragment,
            value_head_count,
            query_key_head_count: self.query_key_head_count,
            key_dimension: self.key_dimension,
            value_dimension: self.value_dimension,
        };

        kernels
            .gated_delta_rule()
            .normalize_delta_rule_heads_and_derive_chunk_coefficients(
                kernels.device(),
                &NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
                    query_columns: TokenRowColumns {
                        rows: *query_key_value_rows,
                        row_column_count,
                        first_column: 0,
                    },
                    first_key_column: query_or_key_width.get(),
                    token_gates,
                    token_positions: *token_positions,
                    token_count: self.token_count,
                    sequences,
                    chunks: case_device_memory.uploaded_delta_rule_chunks(&self.sequences)?,
                    states: delta_rule_states,
                    normalization: self.normalization,
                    normalized_queries: *normalized_queries,
                    normalized_keys: *normalized_keys,
                    chunk_coefficients,
                    defer_state_update: false,
                },
            )
            .map_err(KernelFamiliesTestsError::GatedDeltaRuleKernelNotRun)?;
        kernels
            .gated_delta_rule()
            .gated_delta_rule_heads(
                kernels.device(),
                &GatedDeltaRuleHeads {
                    token_inputs: DeltaRuleTokenInputs {
                        queries: *normalized_queries,
                        keys: *normalized_keys,
                        values: TokenRowColumns {
                            rows: *query_key_value_rows,
                            row_column_count,
                            first_column: first_value_column.get(),
                        },
                        token_gates,
                        token_positions: *token_positions,
                        token_count: self.token_count,
                    },
                    chunk_coefficients,
                    sequences,
                    states: delta_rule_states,
                    mid_segment_snapshot_saves,
                    outputs: *outputs,
                    defer_state_update: false,
                },
            )
            .map_err(KernelFamiliesTestsError::GatedDeltaRuleKernelNotRun)?;

        Ok(DeltaRuleKernelResults {
            outputs: case_device_memory.downloaded(&outputs, &Bf16Dtype)?,
            normalized_queries: case_device_memory.downloaded(&normalized_queries, &Bf16Dtype)?,
            normalized_keys: case_device_memory.downloaded(&normalized_keys, &Bf16Dtype)?,
            log_decays_and_betas: case_device_memory.downloaded(
                &CudaDeviceAllocation {
                    region: token_gates,
                },
                &F32Dtype,
            )?,
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be read, or of state offsets that overflow or pass the downloaded bytes.
    pub fn state_matrix_bytes(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        DeltaRuleCaseStates { allocation, .. }: &DeltaRuleCaseStates,
    ) -> Result<Vec<u8>, KernelFamiliesTestsError> {
        let downloaded = case_device_memory.downloaded_bytes(allocation)?;
        let slot_fragment_byte_counts = self.slot_fragment_byte_counts()?;
        let to_usize = |byte_count: u64| {
            usize::try_from(byte_count).map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
        };
        let slot_byte_count = to_usize(
            slot_fragment_byte_counts
                .iter()
                .try_fold(0_u64, |sum, &byte_count| sum.checked_add(byte_count))
                .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?,
        )?;
        let state_byte_count = to_usize(
            slot_fragment_byte_counts
                .first()
                .copied()
                .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?,
        )?;
        let value_head_count = Self::usize_of(self.token_gates.value_head_count)?;

        (0..Self::usize_of(self.sequence_slot_count)?)
            .flat_map(|slot| {
                (0..value_head_count).map(move |head| {
                    slot.checked_mul(slot_byte_count).and_then(|slot_offset| {
                        head.checked_mul(state_byte_count)?.checked_add(slot_offset)
                    })
                })
            })
            .map(|first_byte| {
                first_byte
                    .and_then(|first_byte| {
                        downloaded.get(first_byte..first_byte.checked_add(state_byte_count)?)
                    })
                    .map(<[u8]>::to_vec)
                    .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
            })
            .collect::<Result<Vec<Vec<u8>>, KernelFamiliesTestsError>>()
            .map(|states| states.concat())
    }

    /// # Errors
    ///
    /// Returns [`KernelFamiliesTestsError::DeviceMemoryNotAllocated`] or [`KernelFamiliesTestsError::DeviceMemoryNotWritten`] when zeroed states or their fragment addresses cannot be placed on the device, or [`KernelFamiliesTestsError::CaseArithmeticOverflow`] when their size overflows.
    pub fn zeroed_states(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
    ) -> Result<DeltaRuleCaseStates, KernelFamiliesTestsError> {
        let value_head_count = self.token_gates.value_head_count;
        let slot_fragment_byte_counts = self.slot_fragment_byte_counts()?;
        let slot_byte_count = slot_fragment_byte_counts
            .iter()
            .try_fold(0_u64, |sum, &byte_count| sum.checked_add(byte_count))
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
        let fragment_offsets: Vec<u64> = slot_fragment_byte_counts
            .iter()
            .scan(Some(0_u64), |next_offset, &byte_count| {
                let offset = *next_offset;

                *next_offset = offset.and_then(|offset| offset.checked_add(byte_count));

                Some(offset)
            })
            .collect::<Option<Vec<u64>>>()
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
        let allocation = case_device_memory.uploaded(&vec![
            0;
            usize::try_from(slot_byte_count)
                .ok()
                .and_then(|byte_count| byte_count
                    .checked_mul(usize::try_from(self.sequence_slot_count.get()).ok()?))
                .ok_or(
                    KernelFamiliesTestsError::CaseArithmeticOverflow
                )?
        ])?;
        let base_device_pointer = allocation.device_pointer;
        let address_bytes = (0..u64::from(self.sequence_slot_count.get()))
            .flat_map(|slot| {
                fragment_offsets.iter().map(move |&offset| {
                    slot.checked_mul(slot_byte_count)
                        .and_then(|slot_offset| slot_offset.checked_add(offset))
                        .and_then(|byte_offset| base_device_pointer.checked_add(byte_offset))
                        .map(u64::to_le_bytes)
                        .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
                })
            })
            .collect::<Result<Vec<[u8; 8]>, KernelFamiliesTestsError>>()?
            .concat();
        let addresses = case_device_memory.uploaded(&address_bytes)?;
        let fragments_per_sequence_slot = u32::try_from(slot_fragment_byte_counts.len())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;

        Ok(DeltaRuleCaseStates {
            allocation,
            fragments: RecurrentStateFragments {
                addresses: *addresses,
                sequence_slot_count: self.sequence_slot_count,
                fragments_per_sequence_slot,
                first_fragment: 0,
            },
            first_open_chunk_rows_fragment: value_head_count.get(),
            first_open_chunk_keys_fragment: value_head_count
                .get()
                .checked_mul(2)
                .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?,
        })
    }

    fn allocated_chunk_coefficients(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
    ) -> Result<DeltaRuleChunkCoefficients, KernelFamiliesTestsError> {
        let value_head_count = self.token_gates.value_head_count;
        let row_byte_count = self.element_byte_count(
            value_head_count
                .checked_mul(DeltaRuleChunkCoefficients::tokens_per_chunk())
                .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?,
            size_of::<f32>(),
        )?;

        Ok(DeltaRuleChunkCoefficients {
            residual_weights: *case_device_memory.allocated(row_byte_count)?,
            query_coefficients: *case_device_memory.allocated(row_byte_count)?,
            decays_to_chunk_end: *case_device_memory.allocated(row_byte_count)?,
            decays_since_chunk_start: *case_device_memory
                .allocated(self.element_byte_count(value_head_count, size_of::<f32>())?)?,
        })
    }

    fn derived_token_gates(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<CudaDeviceRegion, KernelFamiliesTestsError> {
        let companion_convolution = ConvolutionCase::zeroed_with_one_channel(
            self.token_count,
            self.sequences.clone(),
            self.sequence_slot_count,
        )?;
        let companion_convolution_states =
            companion_convolution.zeroed_states(case_device_memory)?;
        let token_gates = self
            .token_gates
            .uploaded_derivation(case_device_memory, TokenGateInputPlacement::SeparateRows)?;

        kernels
            .gated_delta_rule()
            .convolve_channels_and_derive_token_gates(
                kernels.device(),
                &ConvolveChannelsAndDeriveTokenGates {
                    convolution: companion_convolution
                        .uploaded_convolution(case_device_memory, &companion_convolution_states)?,
                    token_gates,
                },
            )
            .map_err(KernelFamiliesTestsError::GatedDeltaRuleKernelNotRun)
            .map(|()| token_gates.token_gates)
    }

    fn element_byte_count(
        &self,
        elements_per_token: NonZeroU32,
        element_byte_count: usize,
    ) -> Result<usize, KernelFamiliesTestsError> {
        Self::usize_of(self.token_count)?
            .checked_mul(Self::usize_of(elements_per_token)?)
            .and_then(|elements| elements.checked_mul(element_byte_count))
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
    }

    fn query_key_value_rows(
        &self,
        query_or_key_width: NonZeroU32,
        value_width: NonZeroU32,
    ) -> Result<Vec<f32>, KernelFamiliesTestsError> {
        let query_or_key_width = Self::usize_of(query_or_key_width)?;
        let value_width = Self::usize_of(value_width)?;
        let token_part = |elements: &[f32], width: usize, token_index: usize| {
            token_index
                .checked_mul(width)
                .and_then(|start| elements.get(start..start.checked_add(width)?))
                .map(<[f32]>::to_vec)
                .ok_or(KernelFamiliesTestsError::TokenOperandMissing { token_index })
        };

        (0..Self::usize_of(self.token_count)?)
            .map(|token| {
                Ok([
                    token_part(&self.queries, query_or_key_width, token)?,
                    token_part(&self.keys, query_or_key_width, token)?,
                    token_part(&self.values, value_width, token)?,
                ]
                .concat())
            })
            .collect::<Result<Vec<Vec<f32>>, KernelFamiliesTestsError>>()
            .map(|token_rows| token_rows.concat())
    }

    fn replay_tokens(
        &self,
        &DeltaRuleCaseSequence {
            first_position,
            token_start,
            token_count,
            ..
        }: &DeltaRuleCaseSequence,
        head: usize,
        DeltaRuleKernelResults {
            normalized_queries,
            normalized_keys,
            log_decays_and_betas,
            ..
        }: &DeltaRuleKernelResults,
        values: &[f64],
    ) -> Result<Vec<DeltaRuleReplayToken>, KernelFamiliesTestsError> {
        let value_head_count = Self::usize_of(self.token_gates.value_head_count)?;
        let query_key_head_count = Self::usize_of(self.query_key_head_count)?;
        let key_dimension = Self::usize_of(self.key_dimension)?;
        let value_dimension = Self::usize_of(self.value_dimension)?;
        let query_key_head = head
            .checked_div(
                value_head_count
                    .checked_div(query_key_head_count)
                    .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?,
            )
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
        let exact_run = |elements: &[f64], width: usize, row: usize| {
            elements
                .chunks_exact(width)
                .nth(row)
                .map(|run| {
                    run.iter()
                        .copied()
                        .map(ValueWithErrorBound::exact)
                        .collect()
                })
                .ok_or(KernelFamiliesTestsError::SlotHeadMissing { slot_head: row })
        };

        (0..token_count)
            .map(|offset| {
                let token = usize::try_from(token_start.saturating_add(offset))
                    .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
                let query_key_row = token
                    .checked_mul(query_key_head_count)
                    .and_then(|row| row.checked_add(query_key_head))
                    .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
                let head_row = token
                    .checked_mul(value_head_count)
                    .and_then(|row| row.checked_add(head))
                    .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
                let gate: Vec<ValueWithErrorBound> = exact_run(log_decays_and_betas, 2, head_row)?;

                Ok(DeltaRuleReplayToken {
                    position: first_position.saturating_add(offset),
                    key: exact_run(normalized_keys, key_dimension, query_key_row)?,
                    query: exact_run(normalized_queries, key_dimension, query_key_row)?,
                    value: exact_run(values, value_dimension, head_row)?,
                    log_decay: gate.first().copied().ok_or(
                        KernelFamiliesTestsError::SlotHeadMissing {
                            slot_head: head_row,
                        },
                    )?,
                    beta: gate.last().copied().ok_or(
                        KernelFamiliesTestsError::SlotHeadMissing {
                            slot_head: head_row,
                        },
                    )?,
                })
            })
            .collect()
    }

    fn slot_fragment_byte_counts(&self) -> Result<Vec<u64>, KernelFamiliesTestsError> {
        let tokens_per_chunk = DeltaRuleChunkCoefficients::tokens_per_chunk().get();
        let byte_count = |byte_count: Option<u32>| {
            byte_count
                .map(u64::from)
                .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
        };
        let state_byte_count = byte_count(
            self.key_dimension
                .get()
                .checked_mul(self.value_dimension.get())
                .and_then(|elements| elements.checked_mul(4)),
        )?;
        let open_chunk_byte_count = byte_count(
            tokens_per_chunk
                .checked_mul(self.value_dimension.get())
                .and_then(|elements| elements.checked_add(tokens_per_chunk))
                .and_then(|elements| {
                    tokens_per_chunk.checked_mul(tokens_per_chunk).and_then(
                        |residual_weight_elements| elements.checked_add(residual_weight_elements),
                    )
                })
                .and_then(|elements| elements.checked_mul(4)),
        )?;
        let chunk_key_byte_count = byte_count(
            tokens_per_chunk
                .checked_mul(self.key_dimension.get())
                .and_then(|elements| elements.checked_mul(2)),
        )?;
        let value_head_count = self.token_gates.value_head_count.get();

        Ok((0..value_head_count)
            .map(|_| state_byte_count)
            .chain((0..value_head_count).map(|_| open_chunk_byte_count))
            .chain((0..self.query_key_head_count.get()).map(|_| chunk_key_byte_count))
            .collect())
    }

    /// The kernel projects each warp's keys in one chain of K steps of `mma_k` keys, as many as a chunk's rows
    /// (`static_assert(chunk_rows == mma_k)` in `delta_rule_tensor_core_chunk.cuh`), the low and then the high BF16 parts of the state per step, and adds the two warps' chains;
    /// steps past the key dimension add exact zeros and lose nothing (`project_warp_state`).
    fn state_projection_dot_rounding(
        &self,
    ) -> Result<SplitBf16MmaDotRounding, KernelFamiliesTestsError> {
        let instructions_per_step = 2;
        let warp_chain_additions = 1;

        self.key_dimension
            .get()
            .div_ceil(DeltaRuleChunkCoefficients::tokens_per_chunk().get())
            .checked_mul(instructions_per_step)
            .map(|chained_instructions| SplitBf16MmaDotRounding {
                split_operands: 1,
                chained_instructions,
                chain_additions: warp_chain_additions,
            })
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
    }

    fn token_position_bytes(&self) -> Result<Vec<u8>, KernelFamiliesTestsError> {
        let mut positions = vec![0; Self::usize_of(self.token_count)?];

        for &DeltaRuleCaseSequence {
            first_position,
            token_start,
            token_count,
            ..
        } in &self.sequences
        {
            for offset in 0..token_count {
                let token = usize::try_from(token_start.saturating_add(offset))
                    .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;

                *positions.get_mut(token).ok_or(
                    KernelFamiliesTestsError::TokenOperandMissing { token_index: token },
                )? = first_position.saturating_add(offset);
            }
        }

        Ok(positions
            .iter()
            .flat_map(|position: &u32| position.to_le_bytes())
            .collect())
    }

    fn usize_of(value: NonZeroU32) -> Result<usize, KernelFamiliesTestsError> {
        usize::try_from(value.get()).map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
    }
}
