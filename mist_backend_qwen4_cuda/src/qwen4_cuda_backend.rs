use std::collections::BTreeSet;
use std::mem;
use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_argmax_slice_reduction::highest_vocabulary_logit_row::HighestVocabularyLogitRow;
use mist_backend::backend::Backend;
use mist_backend::backend_memory_footprint::BackendMemoryFootprint;
use mist_backend::backend_profile::BackendProfile;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::mtp_draft_chain_output::MtpDraftChainOutput;
use mist_backend::mtp_draft_chain_sequence::MtpDraftChainSequence;
use mist_backend::mtp_draft_readout::MtpDraftReadout;
use mist_backend::mtp_draft_sequence::MtpDraftSequence;
use mist_backend::sequence_pages_source::SequencePagesSource;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_backend::speculative_verification_commit::SpeculativeVerificationCommit;
use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_event::CudaEvent;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_gated_delta_rule_kernels::causal_convolve_channels::CausalConvolveChannels;
use mist_cuda_gated_delta_rule_kernels::commit_convolution_history::CommitConvolutionHistory;
use mist_cuda_gated_delta_rule_kernels::convolution_states::ConvolutionStates;
use mist_cuda_gated_delta_rule_kernels::convolve_channels_and_derive_token_gates::ConvolveChannelsAndDeriveTokenGates;
use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::delta_rule_decay_parameters::DeltaRuleDecayParameters;
use mist_cuda_gated_delta_rule_kernels::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use mist_cuda_gated_delta_rule_kernels::delta_rule_states::DeltaRuleStates;
use mist_cuda_gated_delta_rule_kernels::delta_rule_token_gate_inputs::DeltaRuleTokenGateInputs;
use mist_cuda_gated_delta_rule_kernels::delta_rule_token_inputs::DeltaRuleTokenInputs;
use mist_cuda_gated_delta_rule_kernels::derive_delta_rule_token_gates::DeriveDeltaRuleTokenGates;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_heads::GatedDeltaRuleHeads;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_launch::GatedDeltaRuleLaunch;
use mist_cuda_gated_delta_rule_kernels::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::recurrent_state_fragments::RecurrentStateFragments;
use mist_cuda_gated_delta_rule_kernels::segment_chunks::SegmentChunks;
use mist_cuda_gated_delta_rule_kernels::slotted_sequences::SlottedSequences;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_logit_sampling_kernels::constants::SAMPLED_LOGIT_RECORD_BYTE_COUNT;
use mist_cuda_logit_sampling_kernels::sampled_logit_record_decoder::SampledLogitRecordDecoder;
use mist_cuda_qwen4_mtp_chain_kernels::advance_mtp_chain_step::AdvanceMtpChainStep;
use mist_cuda_qwen4_mtp_chain_kernels::gather_slot_hyper_states::GatherSlotHyperStates;
use mist_cuda_qwen4_ple_kernels::commit_ple_convolution_history::CommitPleConvolutionHistory;
use mist_cuda_qwen4_ple_kernels::qwen4_ple_launch::Qwen4PleLaunch;
use mist_cuda_qwen4_sparse_attention_kernels::commit_qsa_tail_history::CommitQsaTailHistory;
use mist_cuda_qwen4_sparse_attention_kernels::qwen4_sparse_attention_launch::Qwen4SparseAttentionLaunch;
use mist_qwen4_checkpoint_schema::constants::MAX_CONTEXT_TOKENS;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_qwen4_ngram_hash::qwen4_ngram_hash_parameters::Qwen4NgramHashParameters;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_serving_capacity_plan::embedding_placement::EmbeddingPlacement;
use mist_serving_capacity_plan::startup_execution_profile::StartupExecutionProfile;
use mist_serving_capacity_plan::weight_compression::WeightCompression;
use mist_token_sampler::finite_logits::FiniteLogits;
use mist_token_sampler::finite_logits_error::FiniteLogitsError;
use mist_token_sampler::highest_logit::HighestLogit;
use mist_token_sampler::row_sampling_mode::RowSamplingMode;
use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
use mist_token_sampler::token_logit::TokenLogit;
use mist_token_sampler::token_sampler::TokenSampler;
use mist_token_sampler_top_k_top_p::top_k_top_p_sampler::TopKTopPSampler;

use crate::attention_layer_weights::AttentionLayerWeights;
use crate::decode_graph_cache::DecodeGraphCache;
use crate::decode_graph_key::DecodeGraphKey;
use crate::decode_graph_readout_kind::DecodeGraphReadoutKind;
use crate::decoder_layer_weights::DecoderLayerWeights;
use crate::forward_context::ForwardContext;
use crate::gdn_layer_fragment_offsets::GdnLayerFragmentOffsets;
use crate::gdn_layer_weights::GdnLayerWeights;
use crate::mtp_chain_graph_key::MtpChainGraphKey;
use crate::mtp_chain_initial_graph_key::MtpChainInitialGraphKey;
use crate::mtp_draft_graph_key::MtpDraftGraphKey;
use crate::page_byte_slice::PageByteSlice;
use crate::pending_deferred_verify_state::PendingDeferredVerifyState;
use crate::pending_final_round_readout::PendingFinalRoundReadout;
use crate::pending_qwen4_step::PendingQwen4Step;
use crate::pending_readout_kind::PendingReadoutKind;
use crate::pending_selected_round_readout::PendingSelectedRoundReadout;
use crate::piecewise_mixed_graph_cache::PiecewiseMixedGraphCache;
use crate::prepared_round::PreparedRound;
use crate::prepared_step_rounds::PreparedStepRounds;
use crate::qwen4_backend_capacity::Qwen4BackendCapacity;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::qwen4_device_pools::Qwen4DevicePools;
use crate::qwen4_device_weights::Qwen4DeviceWeights;
use crate::qwen4_host_ple_table::Qwen4HostPleTable;
use crate::qwen4_model_dimensions::Qwen4ModelDimensions;
use crate::readout_destination::ReadoutDestination;
use crate::readout_target::ReadoutTarget;
use crate::round_readout_kind::RoundReadoutKind;
use crate::selected_readout_destination::SelectedReadoutDestination;
use crate::slot_preparation::SlotPreparation;
use crate::slot_resident_state::SlotResidentState;
use crate::snapshot_save_op::SnapshotSaveOp;
use crate::unified_pool_sizing::UnifiedPoolSizing;
use crate::verify_commit_graph_key::VerifyCommitGraphKey;

const DECODE_GRAPH_POOL_BYTES: u64 = 128 * 1024 * 1024;
const DEFAULT_MAX_SPECULATIVE_DRAFT_TOKENS: u32 = 3;
/// Streaming multiprocessor count of the reference RTX 5090 calibration hardware.
const RTX_5090_MULTIPROCESSOR_COUNT: NonZeroU32 = NonZeroU32::MIN.saturating_add(169);

fn decode_graph_key_for_round(
    PreparedRound {
        token_count,
        sequence_count,
        decode_sequence_count,
        conv_chunk_count,
        delta_rule_chunk_count,
        sequence_token_counts,
        readout_kind,
        readout_row_indices,
        selected_readout_row_indices,
        defer_history_commit,
        ..
    }: &PreparedRound,
    max_tokens_per_step: NonZeroU32,
    decode_graphs: &DecodeGraphCache,
) -> Option<DecodeGraphKey> {
    if !selected_readout_row_indices.is_empty() {
        return None;
    }
    let tokens = token_count.get() as usize;
    let has_identity_readout_rows = readout_row_indices.len() == tokens
        && readout_row_indices
            .iter()
            .enumerate()
            .all(|(index, &row)| row as usize == index);
    if !has_identity_readout_rows
        || *conv_chunk_count != *sequence_count
        || (!*defer_history_commit && *delta_rule_chunk_count != *sequence_count)
    {
        return None;
    }

    if !*defer_history_commit {
        if *token_count != *sequence_count {
            return None;
        }
        let graph_readout = match readout_kind {
            RoundReadoutKind::HighestLogit => DecodeGraphReadoutKind::HighestLogit,
            RoundReadoutKind::GpuSampled => DecodeGraphReadoutKind::GpuSampled,
            RoundReadoutKind::None | RoundReadoutKind::FullLogits => return None,
        };
        return decode_graphs
            .bucket_for_batch_size(*sequence_count)
            .map(|sequence_bucket_size| DecodeGraphKey {
                readout_kind: graph_readout,
                sequence_bucket_size,
                tokens_per_sequence: NonZeroU32::MIN,
                defer_history_commit: false,
            });
    }

    sequence_token_counts
        .first()
        .copied()
        .and_then(NonZeroU32::new)
        .filter(|&tokens_per_sequence| {
            *readout_kind == RoundReadoutKind::GpuSampled
                && *decode_sequence_count == 0
                && sequence_token_counts
                    .iter()
                    .all(|&count| count == tokens_per_sequence.get())
        })
        .and_then(|tokens_per_sequence| {
            decode_graphs
                .bucket_for_batch_size(*sequence_count)
                .filter(|bucket| {
                    bucket
                        .get()
                        .checked_mul(tokens_per_sequence.get())
                        .is_some_and(|padded_tokens| padded_tokens <= max_tokens_per_step.get())
                })
                .map(|sequence_bucket_size| DecodeGraphKey {
                    readout_kind: DecodeGraphReadoutKind::GpuSampled,
                    sequence_bucket_size,
                    tokens_per_sequence,
                    defer_history_commit: true,
                })
        })
}

fn mtp_draft_graph_key_for_round(
    PreparedRound {
        token_count,
        sequence_count,
        readout_kind,
        readout_row_indices,
        ..
    }: &PreparedRound,
    decode_graphs: &DecodeGraphCache,
) -> Option<MtpDraftGraphKey> {
    let tokens = token_count.get() as usize;
    let is_single_token_readout = *token_count == *sequence_count
        && *readout_kind == RoundReadoutKind::GpuSampled
        && readout_row_indices.len() == tokens
        && readout_row_indices
            .iter()
            .enumerate()
            .all(|(index, &row)| row as usize == index);
    if !is_single_token_readout {
        return None;
    }
    decode_graphs
        .bucket_for_batch_size(*sequence_count)
        .map(|bucket_size| MtpDraftGraphKey { bucket_size })
}

fn sample_full_logits_on_cpu(
    logits: Vec<f64>,
    vocabulary_token_ids: &AllowedTokenIdSet,
    allowed_token_mask: Option<&AllowedTokenIdSet>,
    disallowed_token_ids: &BTreeSet<u32>,
    sampling: RowSamplingMode,
    sequence_position: u32,
) -> Result<SampledTokenLogit, Qwen4CudaBackendError> {
    match FiniteLogits::new(logits) {
        Err(FiniteLogitsError::NonFiniteLogit { token_id }) => Ok(SampledTokenLogit::NonFinite {
            lowest_non_finite_token_id: token_id,
        }),
        Err(error) => Err(Qwen4CudaBackendError::InvalidLogits(error)),
        Ok(finite) => {
            let retained = finite.retaining(|token_id| {
                vocabulary_token_ids.contains(token_id)
                    && allowed_token_mask.is_none_or(|mask| mask.contains(token_id))
                    && !disallowed_token_ids.contains(&token_id)
            });
            retained.map_or(
                Ok(SampledTokenLogit::NoAllowedTokenId),
                |allowed| match sampling {
                    RowSamplingMode::Greedy => Ok(SampledTokenLogit::Sampled(allowed.highest())),
                    RowSamplingMode::TopKTopP(spec) => Ok(SampledTokenLogit::Sampled(
                        TopKTopPSampler::from_spec(spec).sample(&allowed, sequence_position),
                    )),
                },
            )
        }
    }
}

fn read_i64_tensor(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    name: &str,
) -> Result<Vec<i64>, Qwen4CudaBackendError> {
    checkpoint
        .tensor(name)
        .and_then(LocatedTensor::read_bytes)
        .map_err(|source| Qwen4CudaBackendError::CheckpointTensorUnreadable {
            name: name.to_owned(),
            source: Box::new(source),
        })
        .and_then(|raw| {
            let (chunks, remainder) = raw.as_chunks::<8>();
            remainder
                .is_empty()
                .then(|| {
                    chunks
                        .iter()
                        .map(|&bytes| i64::from_le_bytes(bytes))
                        .collect()
                })
                .ok_or_else(|| Qwen4CudaBackendError::CheckpointTensorInvalid {
                    name: name.to_owned(),
                    reason: "I64 tensor byte length is not a multiple of 8",
                })
        })
}

fn load_ngram_hash_parameters(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    &Qwen4ModelDimensions {
        ple_layer_index,
        ple_shard_count,
        eos_token_id,
        ..
    }: &Qwen4ModelDimensions,
) -> Result<Qwen4NgramHashParameters, Qwen4CudaBackendError> {
    let ple_prefix = format!("model.language_model.layers.{ple_layer_index}.ple.ple_embedding");
    let first_shard_name = format!("{ple_prefix}.ngram_embedding.shard_0.weight");

    read_i64_tensor(checkpoint, &format!("{ple_prefix}.layer_multipliers")).and_then(
        |multipliers| {
            read_i64_tensor(checkpoint, &format!("{ple_prefix}.ngram_heads_offsets")).and_then(
                |offsets| {
                    read_i64_tensor(checkpoint, &format!("{ple_prefix}.ngram_heads_vocab_sizes"))
                        .and_then(|vocab_sizes| {
                            checkpoint
                                .tensor(&first_shard_name)
                                .map_err(|source| {
                                    Qwen4CudaBackendError::CheckpointTensorUnreadable {
                                        name: first_shard_name.clone(),
                                        source: Box::new(source),
                                    }
                                })
                                .and_then(|LocatedTensor { schema_entry, .. }| {
                                    schema_entry.shape.first().copied().ok_or_else(|| {
                                        Qwen4CudaBackendError::CheckpointTensorInvalid {
                                            name: first_shard_name.clone(),
                                            reason: "PLE shard tensor has empty shape",
                                        }
                                    })
                                })
                                .and_then(|rows_per_shard| {
                                    rows_per_shard
                                        .checked_mul(u64::from(ple_shard_count.get()))
                                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                })
                                .and_then(|total_rows| {
                                    Qwen4NgramHashParameters::from_checkpoint_buffers(
                                        &multipliers,
                                        &offsets,
                                        &vocab_sizes,
                                        eos_token_id,
                                        total_rows,
                                    )
                                    .map_err(Qwen4CudaBackendError::NgramHash)
                                })
                        })
                },
            )
        },
    )
}

fn build_backend_profile(
    &Qwen4BackendCapacity {
        tokens_per_kv_page,
        max_tokens_per_step,
        max_kv_pages_per_sequence,
        max_sequences_per_step,
        recurrent_state_slot_count,
        ..
    }: &Qwen4BackendCapacity,
    weights: &Qwen4DeviceWeights,
    host_ple_table: &Qwen4HostPleTable,
    pools: &Qwen4DevicePools,
) -> BackendProfile {
    let tokens_per_kv_page = NonZeroU64::from(tokens_per_kv_page);
    let step_token_budget = NonZeroU64::from(max_tokens_per_step);
    let weights_and_workspace_bytes = weights
        .byte_count()
        .saturating_add(pools.fixed_device_overhead_bytes());
    let host_pinned_memory_bytes = host_ple_table
        .total_host_memory_bytes()
        .saturating_add(pools.pinned_host_bytes())
        .saturating_add(weights.host_pinned_byte_count());

    BackendProfile {
        tokens_per_kv_page,
        max_kv_pages_per_sequence: u64::from(max_kv_pages_per_sequence.get()),
        step_token_budget,
        batch_row_capacity: u64::from(max_sequences_per_step.get()),
        kv_pages_per_recurrent_state: u64::from(pools.kv_pages_per_recurrent_state.get()),
        memory_footprint: BackendMemoryFootprint {
            weights_and_workspace_bytes,
            graph_pool_bytes: DECODE_GRAPH_POOL_BYTES,
            host_pinned_memory_bytes,
            bytes_per_kv_page: pools.bytes_per_kv_page,
            bytes_per_recurrent_state_slot: 0,
            bytes_per_recurrent_state_snapshot_slot: 0,
            recurrent_state_slot_count: u64::from(recurrent_state_slot_count.get()),
            recurrent_state_snapshot_slot_count: 0,
        },
    }
}

fn build_mtp_chain_graph_round(bucket_size: NonZeroU32) -> PreparedRound {
    let bucket = bucket_size.get();
    PreparedRound {
        slot_fragment_bindings: Vec::new(),
        preparations: Vec::new(),
        snapshot_saves: Vec::new(),
        token_count: bucket_size,
        sequence_count: bucket_size,
        decode_sequence_count: 0,
        conv_chunk_count: NonZeroU32::MIN,
        delta_rule_chunk_count: NonZeroU32::MIN,
        token_ids: Vec::new(),
        token_slots: Vec::new(),
        token_positions: Vec::new(),
        token_page_table_offsets: Vec::new(),
        page_tables: Vec::new(),
        sequence_slots: Vec::new(),
        sequence_token_starts: Vec::new(),
        prefill_sequence_token_starts: Vec::new(),
        sequence_token_counts: Vec::new(),
        sequence_past_lengths: Vec::new(),
        sequence_page_table_offsets: Vec::new(),
        conv_token_chunks: Vec::new(),
        delta_rule_chunks: Vec::new(),
        ple_row_ids: Vec::new(),
        readout_row_indices: (0..bucket).collect(),
        readout_destinations: Vec::new(),
        readout_kind: RoundReadoutKind::GpuSampled,
        selected_readout_row_indices: Vec::new(),
        selected_readout_destinations: Vec::new(),
        selected_logit_union_token_ids: Vec::new(),
        defer_history_commit: false,
        pre_round_prev_two_tokens: Vec::new(),
    }
}

fn decode_mtp_chain_outputs(
    bytes: &[u8],
    real_sequence_count: usize,
    bucket_size: usize,
    chain_depth: usize,
) -> Result<MtpDraftChainOutput, Qwen4CudaBackendError> {
    SampledLogitRecordDecoder::decoded_rows(bytes)
        .map_err(Qwen4CudaBackendError::LogitSamplingKernel)
        .map(|rows| {
            let mut per_sequence_drafts =
                vec![Vec::with_capacity(chain_depth); real_sequence_count];
            for step in 0..chain_depth {
                let step_offset = step.saturating_mul(bucket_size);
                for (seq_idx, dst) in per_sequence_drafts.iter_mut().enumerate() {
                    dst.push(rows.get(step_offset.saturating_add(seq_idx)).copied());
                }
            }
            MtpDraftChainOutput {
                per_sequence_drafts,
            }
        })
}

fn enqueue_mtp_chain_advance_on_stream(
    kernels: &KernelFamilies,
    stream: &CudaStream,
    &Qwen4ModelDimensions {
        vocabulary_size, ..
    }: &Qwen4ModelDimensions,
    Qwen4DevicePools {
        workspace: ws,
        hyper_state_row_bytes,
        total_active_slots,
        dummy_active_slot,
        ..
    }: &Qwen4DevicePools,
    &MtpChainAdvanceParams {
        bucket_size,
        input_hyper_row_count,
        step_index,
        advance_for_next_step,
    }: &MtpChainAdvanceParams,
) -> Result<(), Qwen4CudaBackendError> {
    hyper_state_row_bytes
        .checked_div(size_of::<u32>())
        .and_then(|words| u32::try_from(words).ok())
        .and_then(NonZeroU32::new)
        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
        .and_then(|hyper_row_u32_words| {
            kernels
                .qwen4_mtp_chain()
                .enqueue_advance_mtp_chain_step_on_stream(
                    kernels.device(),
                    stream,
                    &AdvanceMtpChainStep {
                        sampled_logit_records: ws.sampled_logit_records,
                        chain_sampled_records: ws.mtp_chain_sampled_records,
                        input_hyper_states: ws.hyper_states,
                        output_hyper_states: ws.ple_keys,
                        sequence_slots: ws.metadata.sequence_slots,
                        sequence_page_table_offsets: ws.metadata.sequence_page_table_offsets,
                        sequence_token_starts: ws.metadata.sequence_token_starts,
                        sequence_token_counts: ws.metadata.sequence_token_counts,
                        sequence_past_lengths: ws.metadata.sequence_past_lengths,
                        token_ids: ws.metadata.token_ids,
                        token_positions: ws.metadata.token_positions,
                        token_page_table_offsets: ws.metadata.token_page_table_offsets,
                        readout_row_indices: ws.metadata.readout_row_indices,
                        single_use_token_ids: ws.mtp_chain_single_use_token_ids,
                        sampling_row_configs: ws.sampling_row_configs,
                        bucket_sequence_count: bucket_size,
                        slot_count: *total_active_slots,
                        dummy_slot: *dummy_active_slot,
                        vocabulary_size,
                        hyper_row_u32_words,
                        input_hyper_row_count,
                        step_index,
                        advance_for_next_step,
                    },
                    DependentLaunch::AtCompletion,
                )
                .map_err(Qwen4CudaBackendError::MtpChainKernel)
        })
}

fn is_mtp_draft_chain_eligible(
    sequences: &[MtpDraftChainSequence],
    chain_depth: NonZeroU32,
    max_tokens_per_step: NonZeroU32,
    max_verify_tokens: u32,
) -> bool {
    if sequences.is_empty() || chain_depth.get() < 2 || chain_depth.get() > max_verify_tokens {
        return false;
    }
    let total_initial_step_tokens: usize = sequences
        .iter()
        .map(
            |MtpDraftChainSequence {
                 initial_step: MtpDraftSequence { token_ids, .. },
                 ..
             }| token_ids.len(),
        )
        .sum();
    total_initial_step_tokens <= max_tokens_per_step.get() as usize
        && sequences.iter().all(
            |MtpDraftChainSequence {
                 initial_step:
                     MtpDraftSequence {
                         commits_mtp_state,
                         token_ids,
                         draft_readout,
                         ..
                     },
                 ..
             }| {
                *commits_mtp_state
                    && !token_ids.is_empty()
                    && token_ids.len() <= max_verify_tokens as usize
                    && matches!(
                        draft_readout,
                        Some(MtpDraftReadout {
                            allowed_token_mask: None,
                            ..
                        })
                    )
            },
        )
}

struct MtpRoundBuilder {
    token_ids: Vec<u32>,
    token_slots: Vec<u32>,
    token_positions: Vec<u32>,
    token_pt_offsets: Vec<u32>,
    page_tables: Vec<u32>,
    seq_slots: Vec<u32>,
    seq_starts: Vec<u32>,
    seq_counts: Vec<u32>,
    seq_past: Vec<u32>,
    seq_pt_offsets: Vec<u32>,
    readout_row_indices: Vec<u32>,
    readout_destinations: Vec<ReadoutDestination>,
}

impl MtpRoundBuilder {
    fn new(sequence_capacity: usize) -> Self {
        Self {
            token_ids: Vec::new(),
            token_slots: Vec::new(),
            token_positions: Vec::new(),
            token_pt_offsets: Vec::new(),
            page_tables: Vec::new(),
            seq_slots: Vec::with_capacity(sequence_capacity),
            seq_starts: Vec::with_capacity(sequence_capacity),
            seq_counts: Vec::with_capacity(sequence_capacity),
            seq_past: Vec::with_capacity(sequence_capacity),
            seq_pt_offsets: Vec::with_capacity(sequence_capacity),
            readout_row_indices: Vec::new(),
            readout_destinations: Vec::new(),
        }
    }

    fn into_prepared_round(self) -> Option<PreparedRound> {
        u32::try_from(self.token_ids.len())
            .ok()
            .and_then(NonZeroU32::new)
            .and_then(|token_count| {
                u32::try_from(self.seq_slots.len())
                    .ok()
                    .and_then(NonZeroU32::new)
                    .map(|sequence_count| {
                        let readout_kind = if self.readout_row_indices.is_empty() {
                            RoundReadoutKind::None
                        } else {
                            RoundReadoutKind::GpuSampled
                        };
                        PreparedRound {
                            slot_fragment_bindings: Vec::new(),
                            preparations: Vec::new(),
                            snapshot_saves: Vec::new(),
                            token_count,
                            sequence_count,
                            decode_sequence_count: 0,
                            conv_chunk_count: NonZeroU32::MIN,
                            delta_rule_chunk_count: NonZeroU32::MIN,
                            token_ids: self.token_ids,
                            token_slots: self.token_slots,
                            token_positions: self.token_positions,
                            token_page_table_offsets: self.token_pt_offsets,
                            page_tables: self.page_tables,
                            sequence_slots: self.seq_slots,
                            sequence_token_starts: self.seq_starts,
                            prefill_sequence_token_starts: Vec::new(),
                            sequence_token_counts: self.seq_counts,
                            sequence_past_lengths: self.seq_past,
                            sequence_page_table_offsets: self.seq_pt_offsets,
                            conv_token_chunks: Vec::new(),
                            delta_rule_chunks: Vec::new(),
                            ple_row_ids: Vec::new(),
                            readout_row_indices: self.readout_row_indices,
                            readout_destinations: self.readout_destinations,
                            readout_kind,
                            selected_readout_row_indices: Vec::new(),
                            selected_readout_destinations: Vec::new(),
                            selected_logit_union_token_ids: Vec::new(),
                            defer_history_commit: false,
                            pre_round_prev_two_tokens: Vec::new(),
                        }
                    })
            })
    }

    fn push_draft_readout(
        &mut self,
        seq_index: usize,
        token_start: u32,
        seg_tokens: u32,
        MtpDraftReadout {
            allowed_token_mask,
            disallowed_token_ids,
        }: &MtpDraftReadout,
    ) {
        self.readout_row_indices
            .push(token_start.saturating_add(seg_tokens.saturating_sub(1)));
        self.readout_destinations.push(ReadoutDestination {
            step_sequence_index: seq_index,
            target: ReadoutTarget::SampledToken {
                sampling: RowSamplingMode::Greedy,
                allowed_token_mask: allowed_token_mask.as_ref().map(Arc::clone),
                disallowed_token_ids: Arc::clone(disallowed_token_ids),
                sequence_position: 0,
                speculative_draft_token_id: None,
            },
        });
    }

    fn push_sequence(
        &mut self,
        slot: u32,
        kv_pages: &[u32],
        first_mtp_pos: u32,
        tokens: &[u32],
    ) -> Result<(), Qwen4CudaBackendError> {
        u32::try_from(self.token_ids.len())
            .ok()
            .and_then(|token_start| {
                u32::try_from(tokens.len()).ok().and_then(|count| {
                    u32::try_from(self.page_tables.len())
                        .ok()
                        .map(|pt_offset| (token_start, count, pt_offset))
                })
            })
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .map(|(token_start, count, pt_offset)| {
                self.page_tables.extend_from_slice(kv_pages);
                for (offset, &tok_id) in tokens.iter().enumerate() {
                    let offset_u32 = u32::try_from(offset).unwrap_or(0);
                    self.token_ids.push(tok_id);
                    self.token_slots.push(slot);
                    self.token_positions
                        .push(first_mtp_pos.saturating_add(offset_u32));
                    self.token_pt_offsets.push(pt_offset);
                }
                self.seq_slots.push(slot);
                self.seq_starts.push(token_start);
                self.seq_counts.push(count);
                self.seq_past.push(first_mtp_pos);
                self.seq_pt_offsets.push(pt_offset);
            })
    }
}

struct VerifyCommitPlan {
    accepted_counts: Vec<u32>,
    conv_accepted_counts: Vec<u32>,
    crossing_slots: Vec<u32>,
    crossing_token_starts: Vec<u32>,
    crossing_accepted_counts: Vec<u32>,
    crossing_pass0_counts: Vec<u32>,
    crossing_pass1_slots: Vec<u32>,
    crossing_pass1_starts: Vec<u32>,
    crossing_pass1_counts: Vec<u32>,
}

impl VerifyCommitPlan {
    fn build(
        PendingDeferredVerifyState {
            sequence_slots,
            sequence_token_starts,
            sequence_token_counts,
            sequence_past_lengths,
            token_ids,
            pre_round_prev_two_tokens,
            ..
        }: &PendingDeferredVerifyState,
        commits: &[SpeculativeVerificationCommit],
        slot_states: &mut [SlotResidentState],
    ) -> Result<Self, Qwen4CudaBackendError> {
        let chunk_size = DeltaRuleChunkCoefficients::tokens_per_chunk();
        let chunk_size_u32 = chunk_size.get();
        let seq_cap = sequence_slots.len();
        let mut plan = Self {
            accepted_counts: Vec::with_capacity(seq_cap),
            conv_accepted_counts: Vec::with_capacity(seq_cap),
            crossing_slots: Vec::new(),
            crossing_token_starts: Vec::new(),
            crossing_accepted_counts: Vec::new(),
            crossing_pass0_counts: Vec::new(),
            crossing_pass1_slots: Vec::new(),
            crossing_pass1_starts: Vec::new(),
            crossing_pass1_counts: Vec::new(),
        };
        for (idx, &slot) in sequence_slots.iter().enumerate() {
            let max_tokens = sequence_token_counts.get(idx).copied().unwrap_or(1);
            let confirmed = commits
                .iter()
                .find(|&&SpeculativeVerificationCommit { sequence_slot, .. }| sequence_slot == slot)
                .map_or(
                    max_tokens,
                    |&SpeculativeVerificationCommit {
                         confirmed_token_count,
                         ..
                     }| confirmed_token_count,
                );
            if confirmed == 0 || confirmed > max_tokens {
                return Err(Qwen4CudaBackendError::InvalidStep {
                    reason: "confirmed token count outside deferred verify range",
                });
            }
            plan.accepted_counts.push(confirmed);

            let token_start = sequence_token_starts.get(idx).copied().unwrap_or(0);
            let first_row = sequence_past_lengths.get(idx).copied().unwrap_or(0) % chunk_size;
            let end_row = first_row.saturating_add(confirmed);
            if end_row >= chunk_size_u32 {
                let pass0_tokens = chunk_size_u32.saturating_sub(first_row);
                let pass1_tokens = end_row.saturating_sub(chunk_size_u32);
                plan.conv_accepted_counts.push(0);
                plan.crossing_slots.push(slot);
                plan.crossing_token_starts.push(token_start);
                plan.crossing_accepted_counts.push(confirmed);
                plan.crossing_pass0_counts.push(pass0_tokens);
                if pass1_tokens > 0 {
                    plan.crossing_pass1_slots.push(slot);
                    plan.crossing_pass1_starts
                        .push(token_start.saturating_add(pass0_tokens));
                    plan.crossing_pass1_counts.push(pass1_tokens);
                }
            } else {
                plan.conv_accepted_counts.push(confirmed);
            }

            pre_round_prev_two_tokens
                .get(idx)
                .copied()
                .into_iter()
                .for_each(|pre_two| {
                    slot_states.get_mut(slot as usize).into_iter().for_each(
                        |SlotResidentState {
                             prev_two_tokens, ..
                         }| {
                            let slice_start = token_start as usize;
                            let slice_end = slice_start.saturating_add(confirmed as usize);
                            let mut prev = pre_two;
                            for &tok in token_ids.get(slice_start..slice_end).unwrap_or_default() {
                                prev = [prev[1], tok];
                            }
                            *prev_two_tokens = prev;
                        },
                    );
                });
        }
        Ok(plan)
    }

    fn stage_u32_slice(
        staging: &mut [u8],
        base_offset: usize,
        array_index: usize,
        stride: usize,
        words: &[u32],
    ) -> Result<(), Qwen4CudaBackendError> {
        let start = base_offset.saturating_add(array_index.saturating_mul(stride));
        let byte_len = words.len().saturating_mul(size_of::<u32>());
        staging
            .get_mut(start..start.saturating_add(byte_len))
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .map(|dst| {
                for (chunk, &word) in dst.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                    *chunk = word.to_le_bytes();
                }
            })
    }

    fn upload_to_device(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        Qwen4DevicePools {
            pinned_host_staging,
            pinned_verify_commit_offset_bytes,
            workspace,
            ..
        }: &mut Qwen4DevicePools,
    ) -> Result<(), Qwen4CudaBackendError> {
        let commit_offset = *pinned_verify_commit_offset_bytes;
        let stride = workspace.verify_accepted_counts.byte_count;
        if self.crossing_slots.is_empty() {
            let byte_len = self.accepted_counts.len().saturating_mul(size_of::<u32>());
            Self::stage_u32_slice(
                pinned_host_staging.as_mut_slice(),
                commit_offset,
                0,
                stride,
                &self.accepted_counts,
            )
            .and_then(|()| {
                stream
                    .copy_pinned_host_to_device_async(
                        device,
                        pinned_host_staging,
                        commit_offset,
                        &workspace.verify_accepted_counts,
                        0,
                        byte_len,
                    )
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
        } else {
            let arrays: [&[u32]; 9] = [
                &self.accepted_counts,
                &self.conv_accepted_counts,
                &self.crossing_slots,
                &self.crossing_token_starts,
                &self.crossing_accepted_counts,
                &self.crossing_pass0_counts,
                &self.crossing_pass1_slots,
                &self.crossing_pass1_starts,
                &self.crossing_pass1_counts,
            ];
            let staging = pinned_host_staging.as_mut_slice();
            arrays
                .iter()
                .enumerate()
                .try_for_each(|(index, words)| {
                    Self::stage_u32_slice(staging, commit_offset, index, stride, words)
                })
                .and_then(|()| {
                    stream
                        .copy_pinned_host_to_device_async(
                            device,
                            pinned_host_staging,
                            commit_offset,
                            &workspace.verify_commit_u32_block,
                            0,
                            workspace.verify_commit_u32_block.byte_count,
                        )
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                })
        }
    }
}

struct EagerMtpSyncSegment {
    slot: u32,
    token_start: u32,
    token_count: u32,
    first_token_position: u32,
}

struct GdnReplayContext<'ctx> {
    kernels: &'ctx KernelFamilies,
    stream: &'ctx CudaStream,
    dimensions: &'ctx Qwen4ModelDimensions,
    pools: &'ctx Qwen4DevicePools,
}

struct GdnCrossingReplayParams {
    qkv_width: NonZeroU32,
    token_count: NonZeroU32,
    crossing_count: NonZeroU32,
    pass1_count: Option<NonZeroU32>,
    chunk_coefficients: DeltaRuleChunkCoefficients,
}

struct PreparedMtpChainInitialStep {
    round: PreparedRound,
    single_use_token_ids: Vec<u32>,
    token_bucket: NonZeroU32,
}

struct MtpChainAdvanceParams {
    bucket_size: NonZeroU32,
    input_hyper_row_count: NonZeroU32,
    step_index: u32,
    advance_for_next_step: bool,
}

#[derive(Clone, Copy)]
struct SlotMtpSyncedUpdate {
    slot_idx: usize,
    synced_len: u32,
}

#[derive(Clone, Copy)]
enum RoundGraphPlan {
    Decode(DecodeGraphKey),
    PiecewiseMixed(NonZeroU32),
}

struct StreamBundle {
    compute: CudaStream,
    transfer: CudaStream,
    ple_ready: CudaEvent,
}

impl StreamBundle {
    fn new(device: &CudaDevice) -> Result<Self, Qwen4CudaBackendError> {
        CudaStream::new(device)
            .and_then(|compute| {
                CudaStream::new(device).and_then(|transfer| {
                    CudaEvent::new(device).map(|ple_ready| Self {
                        compute,
                        transfer,
                        ple_ready,
                    })
                })
            })
            .map_err(Qwen4CudaBackendError::CudaDriver)
    }
}

/// Single-model Qwen4 CUDA inference backend with unified KV/state device memory and host-RAM PLE n-gram streaming.
///
/// Call [`Self::unload`] for explicit checked release of device pools, weights, and kernel modules.
/// Field declaration order also guarantees safe `Drop` ordering: streams and events drop before
/// cached CUDA graphs, device pools, host PLE staging, weights, and finally `kernels` (which
/// releases the primary context).
#[derive(Debug)]
pub struct Qwen4CudaBackend {
    compute_stream: CudaStream,
    transfer_stream: CudaStream,
    ple_ready_event: CudaEvent,
    decode_graphs: DecodeGraphCache,
    piecewise_mixed_graphs: PiecewiseMixedGraphCache,
    pools: Qwen4DevicePools,
    host_ple_table: Qwen4HostPleTable,
    weights: Qwen4DeviceWeights,
    ngram_hash: Qwen4NgramHashParameters,
    vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    slot_states: Vec<SlotResidentState>,
    snapshot_prev_two: Vec<[u32; 2]>,
    slot_mtp_synced_len: Vec<u32>,
    slot_mtp_kv_ring_min_valid_positions: Vec<u32>,
    snapshot_mtp_synced_len: Vec<u32>,
    pending_deferred_verify: Option<PendingDeferredVerifyState>,
    max_speculative_draft_tokens: u32,
    dimensions: Qwen4ModelDimensions,
    capacity: Qwen4BackendCapacity,
    profile: BackendProfile,
    kernels: KernelFamilies,
}

impl Qwen4CudaBackend {
    /// Loads all Qwen4 weights, host-RAM PLE n-gram shards, and static unified GPU arenas.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendError`] when configuration, checkpoint tensors, PLE shards,
    /// or CUDA allocations/streams fail. On any failure all acquired allocations are freed.
    pub fn load(
        kernels: KernelFamilies,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        dimensions: Qwen4ModelDimensions,
        precision: Qwen4CheckpointPrecision,
        capacity: Qwen4BackendCapacity,
        vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    ) -> Result<Self, Qwen4CudaBackendError> {
        let loaded = dimensions
            .validate()
            .and_then(|()| capacity.validate(&dimensions))
            .and_then(|()| load_ngram_hash_parameters(checkpoint, &dimensions))
            .and_then(|ngram_hash| {
                let device = kernels.device();
                Qwen4HostPleTable::load(
                    device,
                    checkpoint,
                    &dimensions,
                    precision,
                    capacity.max_tokens_per_step.get() as usize,
                )
                .and_then(|host_ple_table| {
                    StreamBundle::new(device).and_then(|streams| {
                        Qwen4DeviceWeights::load_from_checkpoint(
                            &kernels,
                            checkpoint,
                            &dimensions,
                            precision,
                            capacity.embedding_placement,
                            capacity.weight_compression,
                        )
                        .and_then(|weights| {
                            match Qwen4DevicePools::allocate(
                                device,
                                &dimensions,
                                &capacity,
                                precision,
                                &vocabulary_token_ids,
                            ) {
                                Ok(pools) => {
                                    Ok((ngram_hash, streams, host_ple_table, pools, weights))
                                }
                                Err(err) => {
                                    let _: Result<(), Qwen4CudaBackendError> = weights.free(device);
                                    Err(err)
                                }
                            }
                        })
                    })
                })
            });

        loaded.map(|(ngram_hash, streams, host_ple_table, pools, weights)| {
            let profile = build_backend_profile(&capacity, &weights, &host_ple_table, &pools);
            let slot_states = (0..capacity.recurrent_state_slot_count.get())
                .map(|_| SlotResidentState {
                    kv_pages: Vec::with_capacity(capacity.max_kv_pages_per_sequence.get() as usize),
                    recurrent_state_pages: Vec::with_capacity(
                        pools.kv_pages_per_recurrent_state.get() as usize,
                    ),
                    prev_two_tokens: [dimensions.eos_token_id, dimensions.eos_token_id],
                })
                .collect();
            let snapshot_prev_two = vec![
                [dimensions.eos_token_id, dimensions.eos_token_id];
                capacity.kv_page_count.get() as usize
            ];
            let slot_mtp_synced_len = vec![0_u32; pools.total_active_slots.get() as usize];
            let slot_mtp_kv_ring_min_valid_positions =
                vec![0_u32; pools.total_active_slots.get() as usize];
            let snapshot_mtp_synced_len = vec![0_u32; capacity.kv_page_count.get() as usize];
            let max_graph_batch_size = capacity
                .max_sequences_per_step
                .get()
                .min(capacity.max_tokens_per_step.get());
            Self {
                decode_graphs: DecodeGraphCache::with_max_batch_size(max_graph_batch_size),
                piecewise_mixed_graphs: PiecewiseMixedGraphCache::with_max_token_count(
                    capacity.max_tokens_per_step,
                ),
                kernels,
                compute_stream: streams.compute,
                transfer_stream: streams.transfer,
                ple_ready_event: streams.ple_ready,
                weights,
                host_ple_table,
                pools,
                ngram_hash,
                vocabulary_token_ids,
                slot_states,
                snapshot_prev_two,
                slot_mtp_synced_len,
                slot_mtp_kv_ring_min_valid_positions,
                snapshot_mtp_synced_len,
                pending_deferred_verify: None,
                max_speculative_draft_tokens: DEFAULT_MAX_SPECULATIVE_DRAFT_TOKENS,
                dimensions,
                capacity,
                profile,
            }
        })
    }

    /// Overrides the maximum speculative draft depth (`0` disables MTP speculative drafting).
    #[must_use]
    pub fn with_max_speculative_draft_tokens(mut self, count: u32) -> Self {
        self.max_speculative_draft_tokens =
            count.min(Qwen4DevicePools::max_verify_tokens_per_slot().saturating_sub(1));
        self
    }

    /// Derives the maximum deterministic unified-pool serving capacity for `Qwen4-35B-A3B` (`Nvfp4Mixed`) within `memory_budget_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendError::InvalidConfiguration`] when `memory_budget_bytes` cannot fit
    /// model weights, workspace, and at least one active recurrent slot plus one KV page.
    pub fn qwen4_35b_a3b_capacity_for_memory_budget(
        memory_budget_bytes: u64,
    ) -> Result<Qwen4BackendCapacity, Qwen4CudaBackendError> {
        Self::qwen4_35b_a3b_capacity_for_memory_budget_with_max_active_slots(
            memory_budget_bytes,
            None,
        )
    }

    /// Derives deterministic unified-pool serving capacity for `Qwen4-35B-A3B` (`Nvfp4Mixed`) within
    /// `memory_budget_bytes`, clamping active recurrent slots to `max_active_slots` when provided
    /// and redirecting freed slot memory directly into KV cache pages.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendError::InvalidConfiguration`] when `memory_budget_bytes` cannot fit
    /// model weights, workspace, and at least one active recurrent slot plus one KV page.
    pub fn qwen4_35b_a3b_capacity_for_memory_budget_with_max_active_slots(
        memory_budget_bytes: u64,
        max_active_slots: Option<NonZeroU32>,
    ) -> Result<Qwen4BackendCapacity, Qwen4CudaBackendError> {
        const MAX_ACTIVE_SLOTS: u32 = 128;

        let slot_ceiling =
            max_active_slots.map_or(MAX_ACTIVE_SLOTS, |cap| cap.get().min(MAX_ACTIVE_SLOTS));
        let max_context_pages = u32::try_from(MAX_CONTEXT_TOKENS / 64).unwrap_or(4_096);
        Qwen4DeviceWeights::qwen4_35b_a3b_nvfp4_byte_count().and_then(|weights_bytes| {
            (1..=slot_ceiling)
                .rev()
                .find_map(|active_slots| {
                    let slots = NonZeroU32::MIN.saturating_add(active_slots.saturating_sub(1));
                    Qwen4DevicePools::qwen4_35b_a3b_fixed_overhead_and_page_bytes(
                        slots,
                        WeightCompression::None,
                    )
                        .ok()
                        .and_then(
                            |UnifiedPoolSizing {
                                 fixed_overhead_bytes,
                                 page_stride_bytes,
                                 pages_per_recurrent_state,
                             }| {
                                weights_bytes
                                    .checked_add(fixed_overhead_bytes)
                                    .and_then(|sum| sum.checked_add(DECODE_GRAPH_POOL_BYTES))
                                    .and_then(|fixed_total| {
                                        memory_budget_bytes.checked_sub(fixed_total)
                                    })
                                    .and_then(|remaining| remaining.checked_div(page_stride_bytes))
                                    .and_then(|pages| u32::try_from(pages).ok())
                                    .and_then(|kv_page_count| {
                                        active_slots
                                            .checked_mul(pages_per_recurrent_state)
                                            .and_then(|rec| rec.checked_add(active_slots))
                                            .filter(|&min_pages| kv_page_count >= min_pages)
                                            .and_then(|_| {
                                                kv_page_count
                                                    .checked_sub(pages_per_recurrent_state)
                                                    .map(|one_seq| one_seq.min(max_context_pages))
                                            })
                                            .and_then(|one_seq_max_pages| {
                                                NonZeroU32::new(kv_page_count).zip(NonZeroU32::new(
                                                    one_seq_max_pages,
                                                ))
                                            })
                                    })
                                    .map(|(kv_pages, max_seq_pages)| {
                                        Qwen4BackendCapacity::for_qwen4_35b_a3b(
                                            slots,
                                            kv_pages,
                                            max_seq_pages,
                                            EmbeddingPlacement::Device,
                                            WeightCompression::None,
                                        )
                                    })
                            },
                        )
                })
                .ok_or(Qwen4CudaBackendError::InvalidConfiguration {
                    reason: "device memory budget cannot fit Qwen4-35B-A3B weights, workspace, and one recurrent slot",
                })
        })
    }

    /// Returns the deterministic hardware-independent memory and roofline profile for `Qwen4-35B-A3B` (`Nvfp4Mixed`).
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendError`] if pool or weight sizing overflows.
    pub fn qwen4_35b_a3b_startup_execution_profile()
    -> Result<StartupExecutionProfile, Qwen4CudaBackendError> {
        let dims = Qwen4ModelDimensions::qwen4_35b_a3b();
        let embed_tokens_bytes = dims.embed_tokens_byte_count();
        let staging_bytes = dims.dfloat11_staging_byte_count() as u64;
        Qwen4DeviceWeights::qwen4_35b_a3b_nvfp4_byte_count().and_then(|base_device_weights_bytes| {
            Qwen4DevicePools::qwen4_35b_a3b_fixed_overhead_and_page_bytes(
                NonZeroU32::MIN.saturating_add(15),
                WeightCompression::None,
            )
            .and_then(
                |UnifiedPoolSizing {
                     fixed_overhead_bytes: fixed_16,
                     ..
                 }| {
                    Qwen4DevicePools::qwen4_35b_a3b_fixed_overhead_and_page_bytes(
                        NonZeroU32::MIN.saturating_add(31),
                        WeightCompression::None,
                    )
                    .and_then(
                        |UnifiedPoolSizing {
                             fixed_overhead_bytes: fixed_32,
                             page_stride_bytes,
                             pages_per_recurrent_state,
                         }| {
                            let per_slot_overhead = fixed_32.saturating_sub(fixed_16) / 16;
                            let workspace_and_graph_base_bytes = fixed_32
                                .saturating_sub(per_slot_overhead.saturating_mul(33))
                                .saturating_add(DECODE_GRAPH_POOL_BYTES);
                            NonZeroU64::new(page_stride_bytes)
                                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                .map(|bytes_per_kv_page| StartupExecutionProfile {
                                    served_model_id: SERVED_MODEL_ID,
                                    declared_context_tokens: MAX_CONTEXT_TOKENS,
                                    tokens_per_kv_page: NonZeroU64::MIN.saturating_add(63),
                                    bytes_per_kv_page,
                                    kv_pages_per_recurrent_state: u64::from(
                                        pages_per_recurrent_state,
                                    ),
                                    bytes_per_active_slot: per_slot_overhead,
                                    base_device_weights_bytes,
                                    embed_tokens_bytes,
                                    dfloat11_net_device_memory_savings_bytes: 1_150_000_000_u64
                                        .saturating_sub(staging_bytes),
                                    base_host_pinned_bytes: 20_760_000_000,
                                    workspace_and_graph_base_bytes,
                                    workspace_bytes_per_active_slot: 0,
                                    mtp_draft_kv_window_tokens: 2_048,
                                    reference_multiprocessor_count: RTX_5090_MULTIPROCESSOR_COUNT,
                                    steady_state_weight_bytes_read_per_step: 19_500_000_000,
                                    steady_state_kv_bytes_read_per_slot_per_step: 32_000_000,
                                    steady_state_fixed_launch_overhead_nanoseconds_per_step:
                                        3_800_000,
                                    steady_state_compute_nanoseconds_per_slot_per_step: 260_000,
                                    dfloat11_decode_step_overhead_nanoseconds: 8_500_000,
                                    mapped_pinned_host_embedding_step_overhead_nanoseconds: 120_000,
                                    expected_accepted_millitokens_per_step: 2_600,
                                })
                        },
                    )
                },
            )
        })
    }

    /// Maximum number of token IDs supported in one selective option-logit readout for `vocabulary_size`.
    #[must_use]
    pub const fn selected_logit_column_capacity(vocabulary_size: NonZeroU32) -> usize {
        Qwen4DevicePools::selected_logit_column_capacity(vocabulary_size) as usize
    }

    /// Explicitly frees all device allocations, pinned host allocations, streams, and events, returning `KernelFamilies`.
    ///
    /// # Errors
    ///
    /// Returns the first [`Qwen4CudaBackendError`] encountered while releasing resources.
    pub fn unload(self) -> Result<KernelFamilies, Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let results = [
            self.compute_stream
                .synchronize(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            self.transfer_stream
                .synchronize(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            self.decode_graphs.destroy(device),
            self.piecewise_mixed_graphs.destroy(device),
            self.pools.free(device),
            self.host_ple_table.free(device),
            self.weights.free(device),
            self.ple_ready_event
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            self.transfer_stream
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
            self.compute_stream
                .destroy(device)
                .map_err(Qwen4CudaBackendError::CudaDriver),
        ];
        results
            .into_iter()
            .fold(Ok(()), Result::and)
            .map(|()| self.kernels)
    }

    fn append_mtp_chain_initial_step_sequence(
        &mut self,
        builder: &mut MtpRoundBuilder,
        single_use_token_ids: &mut Vec<u32>,
        seq_index: usize,
        MtpDraftChainSequence {
            initial_step:
                MtpDraftSequence {
                    sequence_slot,
                    pages_source,
                    first_mtp_position,
                    token_ids,
                    draft_readout,
                    ..
                },
            single_use_token_id,
        }: &MtpDraftChainSequence,
    ) -> Result<(), Qwen4CudaBackendError> {
        u32::try_from(token_ids.len())
            .ok()
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|token_count| {
                self.slot_states
                    .get_mut(*sequence_slot as usize)
                    .ok_or(Qwen4CudaBackendError::InvalidStep {
                        reason: "MTP draft sequence_slot out of range",
                    })
                    .map(
                        |SlotResidentState {
                             kv_pages: resident_pages,
                             ..
                         }| {
                            if let SequencePagesSource::Assigned { kv_pages, .. } = pages_source {
                                resident_pages.clone_from(kv_pages);
                            }
                            resident_pages.clone()
                        },
                    )
                    .and_then(|kv_pages| {
                        u32::try_from(builder.token_ids.len())
                            .ok()
                            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                            .and_then(|token_start| {
                                builder
                                    .push_sequence(
                                        *sequence_slot,
                                        &kv_pages,
                                        *first_mtp_position,
                                        token_ids,
                                    )
                                    .map(|()| {
                                        draft_readout.as_ref().into_iter().for_each(|readout| {
                                            builder.push_draft_readout(
                                                seq_index,
                                                token_start,
                                                token_count,
                                                readout,
                                            );
                                        });
                                        single_use_token_ids
                                            .push(single_use_token_id.unwrap_or(u32::MAX));
                                    })
                            })
                    })
            })
    }

    fn append_mtp_draft_sequence(
        &mut self,
        builder: &mut MtpRoundBuilder,
        seq_index: usize,
        MtpDraftSequence {
            sequence_slot,
            pages_source,
            first_mtp_position,
            token_ids,
            draft_readout,
            ..
        }: &MtpDraftSequence,
    ) -> Result<(), Qwen4CudaBackendError> {
        let max_verify_tokens = Qwen4DevicePools::max_verify_tokens_per_slot();
        let hyper_row_bytes = self.pools.hyper_state_row_bytes;
        let slot_stride = (max_verify_tokens as usize).saturating_mul(hyper_row_bytes);

        u32::try_from(token_ids.len())
            .ok()
            .filter(|&count| count > 0 && count <= max_verify_tokens)
            .ok_or(Qwen4CudaBackendError::InvalidStep {
                reason: "MTP draft sequence token count out of range",
            })
            .and_then(|token_count| {
                let slot_idx = *sequence_slot as usize;
                self.slot_states
                    .get_mut(slot_idx)
                    .ok_or(Qwen4CudaBackendError::InvalidStep {
                        reason: "MTP draft sequence_slot out of range",
                    })
                    .map(
                        |SlotResidentState {
                             kv_pages: resident_pages,
                             ..
                         }| {
                            if let SequencePagesSource::Assigned { kv_pages, .. } = pages_source {
                                resident_pages.clone_from(kv_pages);
                            }
                            resident_pages.clone()
                        },
                    )
                    .and_then(|kv_pages| {
                        u32::try_from(builder.token_ids.len())
                            .ok()
                            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                            .and_then(|token_start| {
                                self.copy_region_slice_async(
                                    self.pools.slot_hyper_states,
                                    slot_idx.saturating_mul(slot_stride),
                                    self.pools.workspace.ple_keys,
                                    (token_start as usize).saturating_mul(hyper_row_bytes),
                                    (token_count as usize).saturating_mul(hyper_row_bytes),
                                )
                                .and_then(|()| {
                                    builder.push_sequence(
                                        *sequence_slot,
                                        &kv_pages,
                                        *first_mtp_position,
                                        token_ids,
                                    )
                                })
                                .map(|()| {
                                    if let Some(readout) = draft_readout {
                                        builder.push_draft_readout(
                                            seq_index,
                                            token_start,
                                            token_count,
                                            readout,
                                        );
                                    }
                                })
                            })
                    })
            })
    }

    fn append_non_deferred_mtp_sync_sequence(
        &mut self,
        sync_builder: &mut MtpRoundBuilder,
        synced_updates: &mut Vec<SlotMtpSyncedUpdate>,
        ring_start_dirty: &mut bool,
        token_ids: &[u32],
        EagerMtpSyncSegment {
            slot,
            token_start,
            token_count: seg_tokens,
            first_token_position: first_pos,
        }: EagerMtpSyncSegment,
    ) -> Result<(), Qwen4CudaBackendError> {
        let slot_idx = slot as usize;
        let synced = self.slot_mtp_synced_len.get(slot_idx).copied().unwrap_or(0);
        let target_mtp_len = first_pos.saturating_add(seg_tokens.saturating_sub(1));
        if synced >= target_mtp_len {
            return Ok(());
        }
        u32::try_from(sync_builder.token_ids.len())
            .ok()
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|mtp_start| {
                self.slot_states
                    .get(slot_idx)
                    .ok_or(Qwen4CudaBackendError::InvalidStep {
                        reason: "sequence_slot out of range",
                    })
                    .map(|SlotResidentState { kv_pages, .. }| kv_pages.clone())
                    .and_then(|kv_pages| {
                        let include_prev_saved =
                            first_pos > 0 && synced == first_pos.saturating_sub(1);
                        let (pair_count, first_mtp_pos, first_tok_offset) = if include_prev_saved {
                            (seg_tokens, first_pos.saturating_sub(1), 0_u32)
                        } else {
                            (seg_tokens.saturating_sub(1), first_pos, 1_u32)
                        };
                        let effective_window = self.pools.mtp_kv_effective_window.get();
                        let skip_pairs = pair_count.saturating_sub(effective_window);
                        let kept_pairs = pair_count.saturating_sub(skip_pairs);
                        let clamped_first_mtp_pos = first_mtp_pos.saturating_add(skip_pairs);
                        if skip_pairs > 0 {
                            let new_ring_start = clamped_first_mtp_pos.saturating_add(1);
                            self.slot_mtp_kv_ring_min_valid_positions
                                .get_mut(slot_idx)
                                .into_iter()
                                .for_each(|entry| {
                                    *entry = (*entry).max(new_ring_start);
                                    *ring_start_dirty = true;
                                });
                        }
                        self.enqueue_mtp_sync_hyper_state_copies(
                            slot_idx,
                            token_start,
                            seg_tokens,
                            include_prev_saved,
                            skip_pairs,
                            mtp_start,
                        )
                        .and_then(|()| {
                            let tok_slice_start = token_start
                                .saturating_add(first_tok_offset)
                                .saturating_add(skip_pairs)
                                as usize;
                            let tok_slice_end = tok_slice_start.saturating_add(kept_pairs as usize);
                            token_ids
                                .get(tok_slice_start..tok_slice_end)
                                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                .and_then(|pair_tokens| {
                                    sync_builder.push_sequence(
                                        slot,
                                        &kv_pages,
                                        clamped_first_mtp_pos,
                                        pair_tokens,
                                    )
                                })
                        })
                        .map(|()| {
                            synced_updates.push(SlotMtpSyncedUpdate {
                                slot_idx,
                                synced_len: target_mtp_len,
                            });
                        })
                    })
            })
    }

    fn build_mtp_chain_initial_step(
        &mut self,
        sequences: &[MtpDraftChainSequence],
        bucket_size: NonZeroU32,
    ) -> Result<PreparedMtpChainInitialStep, Qwen4CudaBackendError> {
        let bucket = bucket_size.get() as usize;
        let mut builder = MtpRoundBuilder::new(bucket);
        let mut single_use_token_ids = Vec::with_capacity(bucket);
        let initial_step_all_single_token = sequences.iter().all(
            |MtpDraftChainSequence {
                 initial_step: MtpDraftSequence { token_ids, .. },
                 ..
             }| token_ids.len() == 1,
        );

        sequences
            .iter()
            .enumerate()
            .try_for_each(|(seq_index, seq)| {
                self.append_mtp_chain_initial_step_sequence(
                    &mut builder,
                    &mut single_use_token_ids,
                    seq_index,
                    seq,
                )
            })
            .and_then(|()| {
                builder
                    .into_prepared_round()
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .map(|mut round| {
                        single_use_token_ids.resize(bucket, u32::MAX);
                        let token_bucket = if initial_step_all_single_token {
                            round.pad_for_mtp_draft_bucket(
                                bucket_size,
                                self.pools.dummy_active_slot,
                                self.pools.dummy_kv_page,
                            );
                            bucket_size
                        } else {
                            round.pad_mtp_chain_initial_step_tail_metadata(
                                bucket_size,
                                self.pools.dummy_active_slot,
                                self.pools.dummy_kv_page,
                            );
                            let token_bucket = DecodeGraphCache::bucket_within_limit(
                                round.token_count,
                                self.capacity.max_tokens_per_step.get(),
                            )
                            .unwrap_or(round.token_count);
                            round.pad_mtp_chain_initial_step_tokens(
                                token_bucket,
                                self.pools.dummy_active_slot,
                            );
                            token_bucket
                        };
                        PreparedMtpChainInitialStep {
                            round,
                            single_use_token_ids,
                            token_bucket,
                        }
                    })
            })
    }

    fn build_mtp_draft_round(
        &mut self,
        sequences: &[MtpDraftSequence],
    ) -> Result<PreparedRound, Qwen4CudaBackendError> {
        let mut builder = MtpRoundBuilder::new(sequences.len());
        sequences
            .iter()
            .enumerate()
            .try_for_each(|(seq_index, seq)| {
                self.append_mtp_draft_sequence(&mut builder, seq_index, seq)
            })
            .and_then(|()| {
                builder
                    .into_prepared_round()
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            })
    }

    fn copy_region_slice_async(
        &self,
        source_region: CudaDeviceRegion,
        source_offset: usize,
        destination_region: CudaDeviceRegion,
        destination_offset: usize,
        byte_count: usize,
    ) -> Result<(), Qwen4CudaBackendError> {
        source_region
            .sub_region(source_offset, byte_count)
            .and_then(|src| {
                destination_region
                    .sub_region(destination_offset, byte_count)
                    .map(|dst| (src, dst))
            })
            .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
            .and_then(|(src, dst)| {
                self.compute_stream
                    .copy_device_to_device_async(self.kernels.device(), &src, &dst)
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
    }

    fn decode_full_logit_outputs(
        &self,
        bytes: &[u8],
        readout_destinations: &[ReadoutDestination],
        outputs: &mut [SequenceReadoutOutput],
    ) -> Result<(), Qwen4CudaBackendError> {
        let vocab = self.dimensions.vocabulary_size.get() as usize;
        let row_bytes = vocab.saturating_mul(size_of::<f32>());
        bytes
            .chunks_exact(row_bytes)
            .zip(readout_destinations)
            .try_for_each(
                |(
                    row_slice,
                    ReadoutDestination {
                        step_sequence_index,
                        target,
                    },
                )| {
                    let logits: Vec<f64> = row_slice
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&word| f64::from(f32::from_le_bytes(word)))
                        .collect();
                    outputs
                        .get_mut(*step_sequence_index)
                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                        .and_then(
                            |SequenceReadoutOutput {
                                 vectors,
                                 highest_vocabulary_logits,
                                 sampled_token_logits,
                                 ..
                             }| match target {
                                ReadoutTarget::FullLogits => {
                                    vectors.push(logits);
                                    Ok(())
                                }
                                ReadoutTarget::HighestLogit => {
                                    HighestLogit::of_logits(logits, |token_id| {
                                        self.vocabulary_token_ids.contains(token_id)
                                    })
                                    .map_err(Qwen4CudaBackendError::InvalidLogits)
                                    .map(|highest| {
                                        highest_vocabulary_logits.push(highest);
                                    })
                                }
                                ReadoutTarget::FilteredHighestLogit {
                                    disallowed_token_ids,
                                } => HighestLogit::of_logits(logits, |token_id| {
                                    self.vocabulary_token_ids.contains(token_id)
                                        && !disallowed_token_ids.contains(&token_id)
                                })
                                .map_err(Qwen4CudaBackendError::InvalidLogits)
                                .map(|highest| {
                                    highest_vocabulary_logits.push(highest);
                                }),
                                ReadoutTarget::SampledToken {
                                    sampling,
                                    allowed_token_mask,
                                    disallowed_token_ids,
                                    sequence_position,
                                    ..
                                } => sample_full_logits_on_cpu(
                                    logits,
                                    &self.vocabulary_token_ids,
                                    allowed_token_mask.as_deref(),
                                    disallowed_token_ids,
                                    *sampling,
                                    *sequence_position,
                                )
                                .map(|sampled| {
                                    sampled_token_logits.push(sampled);
                                }),
                            },
                        )
                },
            )
    }

    fn decode_gpu_sampled_outputs(
        bytes: &[u8],
        readout_destinations: &[ReadoutDestination],
        outputs: &mut [SequenceReadoutOutput],
    ) -> Result<(), Qwen4CudaBackendError> {
        SampledLogitRecordDecoder::decoded_rows(bytes)
            .map_err(Qwen4CudaBackendError::LogitSamplingKernel)
            .and_then(|rows| {
                rows.into_iter().zip(readout_destinations).try_for_each(
                    |(
                        sampled,
                        ReadoutDestination {
                            step_sequence_index,
                            target,
                        },
                    )| {
                        outputs
                            .get_mut(*step_sequence_index)
                            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                            .and_then(
                                |SequenceReadoutOutput {
                                     highest_vocabulary_logits,
                                     sampled_token_logits,
                                     ..
                                 }| match target {
                                    ReadoutTarget::SampledToken { .. } => {
                                        sampled_token_logits.push(sampled);
                                        Ok(())
                                    }
                                    ReadoutTarget::HighestLogit
                                    | ReadoutTarget::FilteredHighestLogit { .. }
                                    | ReadoutTarget::FullLogits => match sampled {
                                        SampledTokenLogit::AcceptedDraft(token_logit)
                                        | SampledTokenLogit::Sampled(token_logit) => {
                                            highest_vocabulary_logits
                                                .push(HighestLogit::Finite(token_logit));
                                            Ok(())
                                        }
                                        SampledTokenLogit::NonFinite {
                                            lowest_non_finite_token_id,
                                        } => {
                                            highest_vocabulary_logits.push(
                                                HighestLogit::NonFinite {
                                                    lowest_non_finite_token_id,
                                                },
                                            );
                                            Ok(())
                                        }
                                        SampledTokenLogit::NoAllowedTokenId => {
                                            Err(Qwen4CudaBackendError::InvalidStep {
                                                reason: "vocabulary token set contains no allowed token IDs",
                                            })
                                        }
                                    },
                                },
                            )
                    },
                )
            })
    }

    fn decode_highest_logit_outputs(
        bytes: &[u8],
        readout_destinations: &[ReadoutDestination],
        outputs: &mut [SequenceReadoutOutput],
    ) -> Result<(), Qwen4CudaBackendError> {
        HighestVocabularyLogitRow::decoded_rows(bytes)
            .map_err(Qwen4CudaBackendError::HighestLogitDecoding)
            .and_then(|rows| {
                rows.into_iter().zip(readout_destinations).try_for_each(
                    |(
                        row,
                        ReadoutDestination {
                            step_sequence_index,
                            ..
                        },
                    )| {
                        let highest = match row {
                            HighestVocabularyLogitRow::Finite { token_id, logit } => {
                                Ok(HighestLogit::Finite(TokenLogit {
                                    token_id,
                                    logit: f64::from(logit),
                                }))
                            }
                            HighestVocabularyLogitRow::NonFinite {
                                lowest_non_finite_token_id,
                            } => Ok(HighestLogit::NonFinite {
                                lowest_non_finite_token_id,
                            }),
                            HighestVocabularyLogitRow::NoVocabularyLogit => {
                                Err(Qwen4CudaBackendError::InvalidStep {
                                    reason: "vocabulary token set contains no allowed token IDs",
                                })
                            }
                        };
                        highest.and_then(|value| {
                            outputs
                                .get_mut(*step_sequence_index)
                                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                .map(
                                    |SequenceReadoutOutput {
                                         highest_vocabulary_logits,
                                         ..
                                     }| {
                                        highest_vocabulary_logits.push(value);
                                    },
                                )
                        })
                    },
                )
            })
    }

    fn decode_selected_logit_outputs(
        bytes: &[u8],
        destinations: &[SelectedReadoutDestination],
        aligned_column_count: usize,
        outputs: &mut [SequenceReadoutOutput],
    ) -> Result<(), Qwen4CudaBackendError> {
        let row_bytes = aligned_column_count.saturating_mul(size_of::<f32>());
        bytes
            .chunks_exact(row_bytes)
            .zip(destinations)
            .try_for_each(
                |(
                    row_slice,
                    SelectedReadoutDestination {
                        step_sequence_index,
                        token_ids,
                        union_column_indices,
                    },
                )| {
                    let word_chunks = row_slice.as_chunks::<4>().0;
                    token_ids
                        .iter()
                        .zip(union_column_indices)
                        .map(|(&token_id, &union_column)| {
                            word_chunks
                                .get(union_column)
                                .copied()
                                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                .map(|word| TokenLogit {
                                    token_id,
                                    logit: f64::from(f32::from_le_bytes(word)),
                                })
                        })
                        .collect::<Result<Vec<TokenLogit>, Qwen4CudaBackendError>>()
                        .and_then(|selected_logits| {
                            outputs
                                .get_mut(*step_sequence_index)
                                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                .map(
                                    |SequenceReadoutOutput {
                                         selected_token_logit_rows,
                                         ..
                                     }| {
                                        selected_token_logit_rows.push(selected_logits);
                                    },
                                )
                        })
                },
            )
    }

    fn enqueue_commit_deferred_history_kernels(
        kernels: &KernelFamilies,
        stream: &CudaStream,
        dimensions: &Qwen4ModelDimensions,
        pools: &Qwen4DevicePools,
        &PendingDeferredVerifyState {
            token_count,
            sequence_count,
            ..
        }: &PendingDeferredVerifyState,
        conv_accepted_counts: CudaDeviceRegion,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = kernels.device();
        let ws = &pools.workspace;
        let dims = dimensions;
        let total_slots = pools.total_active_slots;
        let max_tokens = u64::from(pools.verify_token_capacity.get());

        NonZeroU32::new(dims.gdn_qkv_width())
            .and_then(|gdn_qkv_width| {
                NonZeroU32::new(dims.gdn_layer_count()).and_then(|gdn_layer_count| {
                    NonZeroU32::new(dims.qsa_layer_count()).and_then(|qsa_layer_count| {
                        NonZeroU32::new(dims.hyper_width()).map(|hc_width| {
                            (gdn_qkv_width, gdn_layer_count, qsa_layer_count, hc_width)
                        })
                    })
                })
            })
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(
                |(gdn_qkv_width, gdn_layer_count, qsa_layer_count, hc_width)| {
                    kernels
                        .gated_delta_rule()
                        .enqueue_commit_convolution_history_on_stream(
                            device,
                            stream,
                            &CommitConvolutionHistory {
                                saved_inputs: ws.verify_gdn_conv_inputs,
                                sequences: SlottedSequences {
                                    token_starts: ws.metadata.sequence_token_starts,
                                    token_counts: conv_accepted_counts,
                                    sequence_slots: ws.metadata.sequence_slots,
                                    sequence_count,
                                },
                                token_count,
                                sequence_slot_count: total_slots,
                                channel_count: gdn_qkv_width,
                                kernel_size: dims.linear_attention_conv_kernel_size,
                                recurrent_state_fragment_addresses: pools.gdn_fragment_addresses,
                                fragments_per_sequence_slot: pools.gdn_fragments_per_slot,
                                layer_conv_fragments: ws.verify_layer_conv_fragments,
                                layer_count: gdn_layer_count,
                                layer_input_stride_elements: max_tokens
                                    .saturating_mul(u64::from(gdn_qkv_width.get())),
                            },
                        )
                        .map_err(Qwen4CudaBackendError::GatedDeltaRuleKernel)
                        .and_then(|()| {
                            kernels
                                .qwen4_ple()
                                .launch_on_stream(
                                    device,
                                    stream,
                                    &Qwen4PleLaunch::CommitPleConvolutionHistory(
                                        CommitPleConvolutionHistory {
                                            conv_input: ws.ple_conv_input,
                                            conv_states: pools.ple_conv_states,
                                            sequence_slots: ws.metadata.sequence_slots,
                                            sequence_token_starts: ws
                                                .metadata
                                                .sequence_token_starts,
                                            accepted_token_counts: ws.verify_accepted_counts,
                                            channel_count: hc_width,
                                            kernel_size: dims.ple_conv_kernel_size,
                                            dilation: dims.ple_conv_dilation,
                                            slot_count: total_slots,
                                            sequence_count,
                                            total_token_count: token_count,
                                        },
                                    ),
                                    DependentLaunch::AtCompletion,
                                )
                                .map_err(Qwen4CudaBackendError::PleKernel)
                        })
                        .and_then(|()| {
                            Self::enqueue_commit_qsa_tail_history(
                                kernels,
                                stream,
                                dimensions,
                                pools,
                                qsa_layer_count,
                                sequence_count,
                                token_count,
                            )
                        })
                },
            )
    }

    fn enqueue_commit_qsa_tail_history(
        kernels: &KernelFamilies,
        stream: &CudaStream,
        dimensions: &Qwen4ModelDimensions,
        Qwen4DevicePools {
            workspace: ws,
            total_active_slots,
            verify_token_capacity,
            backbone_qsa_tail_states,
            ..
        }: &Qwen4DevicePools,
        qsa_layer_count: NonZeroU32,
        sequence_count: NonZeroU32,
        token_count: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let dims = dimensions;
        let total_slots = *total_active_slots;
        let max_tokens = u64::from(verify_token_capacity.get());
        let tail_len = u64::from(dims.indexer_compress_ratio.get().saturating_sub(1));
        let tail_layer_stride = u64::from(total_slots.get())
            .saturating_mul(tail_len)
            .saturating_mul(u64::from(dims.indexer_head_dim.get()));
        let qk_layer_stride = max_tokens.saturating_mul(u64::from(dims.qsa_indexer_qk_width()));
        kernels
            .qwen4_sparse_attention()
            .launch_on_stream(
                kernels.device(),
                stream,
                &Qwen4SparseAttentionLaunch::CommitQsaTailHistory(CommitQsaTailHistory {
                    saved_index_qk_rows: ws.verify_qsa_index_qk,
                    compression_tail_states: *backbone_qsa_tail_states,
                    sequence_slots: ws.metadata.sequence_slots,
                    sequence_token_starts: ws.metadata.sequence_token_starts,
                    accepted_token_counts: ws.verify_accepted_counts,
                    sequence_past_lengths: ws.metadata.sequence_past_lengths,
                    indexer_query_head_count: dims.indexer_query_head_count,
                    indexer_head_dim: dims.indexer_head_dim,
                    compress_ratio: dims.indexer_compress_ratio,
                    qk_layer_stride_elements: qk_layer_stride,
                    tail_layer_stride_elements: tail_layer_stride,
                    slot_count: total_slots,
                    sequence_count,
                    layer_count: qsa_layer_count,
                    total_token_count: token_count,
                }),
                DependentLaunch::AtCompletion,
            )
            .map_err(Qwen4CudaBackendError::SparseAttentionKernel)
    }

    fn enqueue_copy_payload_slices(
        &self,
        slot_region: &CudaDeviceRegion,
        unified_pages: &[u32],
        slices: &[PageByteSlice],
        slot_to_pages: bool,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        slices
            .iter()
            .try_fold(
                0_usize,
                |slot_offset,
                 &PageByteSlice {
                     page_index,
                     offset_in_page,
                     byte_count,
                 }| {
                    unified_pages
                        .get(page_index)
                        .copied()
                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                        .and_then(|physical_page| self.pools.unified_page_region(physical_page))
                        .and_then(|page_region| {
                            page_region
                                .sub_region(offset_in_page, byte_count)
                                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                        })
                        .and_then(|page_chunk| {
                            slot_region
                                .sub_region(slot_offset, byte_count)
                                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                                .and_then(|slot_chunk| {
                                    let (source, destination) = if slot_to_pages {
                                        (&slot_chunk, &page_chunk)
                                    } else {
                                        (&page_chunk, &slot_chunk)
                                    };
                                    self.compute_stream
                                        .copy_device_to_device_async(device, source, destination)
                                        .map_err(Qwen4CudaBackendError::CudaDriver)
                                })
                        })
                        .map(|()| slot_offset.saturating_add(byte_count))
                },
            )
            .map(|_| ())
    }

    fn enqueue_copy_persistent_pages(
        &self,
        source_pages: &[u32],
        destination_pages: &[u32],
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let persistent_count = self.pools.persistent_page_count;
        source_pages
            .iter()
            .zip(destination_pages.iter())
            .take(persistent_count)
            .try_for_each(|(&src_page, &dst_page)| {
                self.pools
                    .unified_page_region(src_page)
                    .and_then(|src_region| {
                        self.pools
                            .unified_page_region(dst_page)
                            .and_then(|dst_region| {
                                self.compute_stream
                                    .copy_device_to_device_async(device, &src_region, &dst_region)
                                    .map_err(Qwen4CudaBackendError::CudaDriver)
                            })
                    })
            })
    }

    fn enqueue_copy_slot_side_states(
        &self,
        slot: u32,
        snapshot_pages: &[u32],
        slot_to_pages: bool,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ple_slot_bytes = self.pools.ple_slot_bytes;
        let qsa_tail_slot_bytes = self.pools.qsa_tail_slot_bytes;
        let hyper_slot_bytes = self.pools.hyper_state_row_bytes;
        let slot_hyper_offset = (slot as usize)
            .saturating_mul(Qwen4DevicePools::max_verify_tokens_per_slot() as usize)
            .saturating_mul(hyper_slot_bytes);
        self.pools
            .ple_conv_states
            .sub_region(
                (slot as usize).saturating_mul(ple_slot_bytes),
                ple_slot_bytes,
            )
            .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
            .and_then(|ple_region| {
                self.enqueue_copy_payload_slices(
                    &ple_region,
                    snapshot_pages,
                    &self.pools.ple_snapshot_slices,
                    slot_to_pages,
                )
            })
            .and_then(|()| {
                self.pools
                    .qsa_tail_states
                    .iter()
                    .zip(self.pools.qsa_tail_snapshot_slices.iter())
                    .try_for_each(|(tail_pool, slices)| {
                        tail_pool
                            .sub_region(
                                (slot as usize).saturating_mul(qsa_tail_slot_bytes),
                                qsa_tail_slot_bytes,
                            )
                            .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                            .and_then(|tail_region| {
                                self.enqueue_copy_payload_slices(
                                    &tail_region,
                                    snapshot_pages,
                                    slices,
                                    slot_to_pages,
                                )
                            })
                    })
            })
            .and_then(|()| {
                self.pools
                    .slot_hyper_states
                    .sub_region(slot_hyper_offset, hyper_slot_bytes)
                    .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                    .and_then(|hyper_region| {
                        self.enqueue_copy_payload_slices(
                            &hyper_region,
                            snapshot_pages,
                            &self.pools.last_hyper_state_snapshot_slices,
                            slot_to_pages,
                        )
                    })
            })
    }

    fn enqueue_gdn_crossing_commit_pass(
        &GdnReplayContext {
            kernels,
            stream,
            dimensions,
            pools,
        }: &GdnReplayContext<'_>,
        qkv_width: NonZeroU32,
        token_count: NonZeroU32,
        delta_rule_states: DeltaRuleStates,
        chunk_coefficients: DeltaRuleChunkCoefficients,
        sequences: SlottedSequences,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = kernels.device();
        let ws = &pools.workspace;
        let dims = dimensions;
        let chunks = SegmentChunks {
            chunks: ws.verify_identity_segment_chunks,
            chunk_count: sequences.sequence_count,
        };

        kernels
            .gated_delta_rule()
            .enqueue_normalize_delta_rule_heads_and_derive_chunk_coefficients_on_stream(
                device,
                stream,
                &NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
                    query_columns: TokenRowColumns {
                        rows: ws.gdn_convolved,
                        row_column_count: qkv_width,
                        first_column: 0,
                    },
                    first_key_column: dims.gdn_key_width(),
                    token_gates: ws.gdn_token_gates,
                    token_positions: ws.metadata.token_positions,
                    token_count,
                    sequences,
                    chunks,
                    states: delta_rule_states,
                    normalization: DeltaRuleHeadNormalization {
                        epsilon: f64::from(dims.rms_norm_epsilon),
                        query_scale: 1.0
                            / f64::from(dims.linear_attention_key_head_dim.get()).sqrt(),
                    },
                    normalized_queries: ws.gdn_norm_q,
                    normalized_keys: ws.gdn_norm_k,
                    chunk_coefficients,
                    defer_state_update: false,
                },
            )
            .and_then(|()| {
                let heads_args = GatedDeltaRuleHeads {
                    token_inputs: DeltaRuleTokenInputs {
                        queries: ws.gdn_norm_q,
                        keys: ws.gdn_norm_k,
                        values: TokenRowColumns {
                            rows: ws.gdn_convolved,
                            row_column_count: qkv_width,
                            first_column: dims.gdn_key_width().saturating_mul(2),
                        },
                        token_gates: ws.gdn_token_gates,
                        token_positions: ws.metadata.token_positions,
                        token_count,
                    },
                    chunk_coefficients,
                    sequences,
                    states: delta_rule_states,
                    mid_segment_snapshot_saves: ws.empty_mid_segment_saves,
                    outputs: ws.gdn_heads_out,
                    defer_state_update: false,
                };
                let launch = GatedDeltaRuleLaunch::GatedDeltaRuleHeads(heads_args);
                kernels
                    .gated_delta_rule()
                    .enqueue_on_stream(device, stream, &launch)
            })
            .map_err(Qwen4CudaBackendError::GatedDeltaRuleKernel)
    }

    fn enqueue_gdn_crossing_commit_replay(
        replay: &GdnReplayContext<'_>,
        Qwen4DeviceWeights { layers, .. }: &Qwen4DeviceWeights,
        token_count: NonZeroU32,
        crossing_count: NonZeroU32,
        pass1_count: Option<NonZeroU32>,
    ) -> Result<(), Qwen4CudaBackendError> {
        NonZeroU32::new(replay.dimensions.gdn_qkv_width())
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|qkv_width| {
                let params = GdnCrossingReplayParams {
                    qkv_width,
                    token_count,
                    crossing_count,
                    pass1_count,
                    chunk_coefficients: DeltaRuleChunkCoefficients {
                        residual_weights: replay.pools.workspace.gdn_residual_weights,
                        query_coefficients: replay.pools.workspace.gdn_query_coefficients,
                        decays_to_chunk_end: replay.pools.workspace.gdn_decays_to_chunk_end,
                        decays_since_chunk_start: replay
                            .pools
                            .workspace
                            .gdn_decays_since_chunk_start,
                    },
                };

                layers
                    .iter()
                    .try_for_each(|DecoderLayerWeights { attention, .. }| {
                        let AttentionLayerWeights::Gdn {
                            gdn_layer_index,
                            weights: layer_weights,
                        } = attention
                        else {
                            return Ok(());
                        };
                        Self::enqueue_gdn_crossing_layer_replay(
                            replay,
                            *gdn_layer_index,
                            layer_weights,
                            &params,
                        )
                    })
            })
    }

    fn enqueue_gdn_crossing_layer_conv(
        &GdnReplayContext {
            kernels,
            stream,
            dimensions,
            pools,
        }: &GdnReplayContext<'_>,
        gdn_layer_index: usize,
        conv_fragment: u32,
        &GdnLayerWeights {
            conv1d_f32,
            decay_rates_f64,
            dt_biases_f64,
            ..
        }: &GdnLayerWeights,
        &GdnCrossingReplayParams {
            qkv_width,
            token_count,
            crossing_count,
            ..
        }: &GdnCrossingReplayParams,
    ) -> Result<(), Qwen4CudaBackendError> {
        let ws = &pools.workspace;
        let dims = dimensions;
        let max_tokens = pools.verify_token_capacity.get() as usize;
        let qkv_stride = max_tokens
            .saturating_mul(qkv_width.get() as usize)
            .saturating_mul(size_of::<u16>());
        let ab_stride = max_tokens
            .saturating_mul(dims.linear_attention_value_head_count.get() as usize)
            .saturating_mul(size_of::<u16>());
        ws.verify_gdn_conv_inputs
            .sub_region(gdn_layer_index.saturating_mul(qkv_stride), qkv_stride)
            .and_then(|qkv| {
                ws.verify_gdn_a
                    .sub_region(gdn_layer_index.saturating_mul(ab_stride), ab_stride)
                    .and_then(|decay_a| {
                        ws.verify_gdn_b
                            .sub_region(gdn_layer_index.saturating_mul(ab_stride), ab_stride)
                            .map(|beta_b| (qkv, decay_a, beta_b))
                    })
            })
            .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
            .and_then(|(qkv, decay_a, beta_b)| {
                kernels
                    .gated_delta_rule()
                    .enqueue_convolve_channels_and_derive_token_gates_on_stream(
                        kernels.device(),
                        stream,
                        &ConvolveChannelsAndDeriveTokenGates {
                            convolution: CausalConvolveChannels {
                                inputs: qkv,
                                channel_kernels: conv1d_f32,
                                token_count,
                                sequences: SlottedSequences {
                                    token_starts: ws.verify_crossing_token_starts,
                                    token_counts: ws.verify_crossing_accepted_counts,
                                    sequence_slots: ws.verify_crossing_slots,
                                    sequence_count: crossing_count,
                                },
                                token_chunks: SegmentChunks {
                                    chunks: ws.verify_identity_segment_chunks,
                                    chunk_count: crossing_count,
                                },
                                states: ConvolutionStates {
                                    fragments: RecurrentStateFragments {
                                        addresses: pools.gdn_fragment_addresses,
                                        sequence_slot_count: pools.total_active_slots,
                                        fragments_per_sequence_slot: pools.gdn_fragments_per_slot,
                                        first_fragment: conv_fragment,
                                    },
                                    channel_count: qkv_width,
                                    kernel_size: dims.linear_attention_conv_kernel_size,
                                },
                                mid_segment_snapshot_saves: ws.empty_mid_segment_saves,
                                outputs: ws.gdn_convolved,
                                defer_state_update: false,
                            },
                            token_gates: DeriveDeltaRuleTokenGates {
                                gate_inputs: DeltaRuleTokenGateInputs {
                                    decay_inputs: TokenRowColumns {
                                        rows: decay_a,
                                        row_column_count: dims.linear_attention_value_head_count,
                                        first_column: 0,
                                    },
                                    beta_inputs: TokenRowColumns {
                                        rows: beta_b,
                                        row_column_count: dims.linear_attention_value_head_count,
                                        first_column: 0,
                                    },
                                },
                                decay_parameters: DeltaRuleDecayParameters {
                                    decay_rates: decay_rates_f64,
                                    dt_biases: dt_biases_f64,
                                },
                                token_count,
                                value_head_count: dims.linear_attention_value_head_count,
                                token_gates: ws.gdn_token_gates,
                            },
                        },
                    )
                    .map_err(Qwen4CudaBackendError::GatedDeltaRuleKernel)
            })
    }

    fn enqueue_gdn_crossing_layer_replay(
        replay: &GdnReplayContext<'_>,
        gdn_layer_index: usize,
        weights: &GdnLayerWeights,
        params: &GdnCrossingReplayParams,
    ) -> Result<(), Qwen4CudaBackendError> {
        let &GdnCrossingReplayParams {
            qkv_width,
            token_count,
            crossing_count,
            pass1_count,
            chunk_coefficients,
        } = params;
        let ws = &replay.pools.workspace;
        let dims = replay.dimensions;
        replay
            .pools
            .gdn_layer_fragments
            .get(gdn_layer_index)
            .copied()
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(
                |GdnLayerFragmentOffsets {
                     conv,
                     first_value_head,
                     first_open_chunk_rows,
                     first_open_chunk_keys,
                 }| {
                    let delta_rule_states = DeltaRuleStates {
                        fragments: RecurrentStateFragments {
                            addresses: replay.pools.gdn_fragment_addresses,
                            sequence_slot_count: replay.pools.total_active_slots,
                            fragments_per_sequence_slot: replay.pools.gdn_fragments_per_slot,
                            first_fragment: first_value_head,
                        },
                        first_open_chunk_rows_fragment: first_open_chunk_rows,
                        first_open_chunk_keys_fragment: first_open_chunk_keys,
                        value_head_count: dims.linear_attention_value_head_count,
                        query_key_head_count: dims.linear_attention_key_head_count,
                        key_dimension: dims.linear_attention_key_head_dim,
                        value_dimension: dims.linear_attention_value_head_dim,
                    };

                    Self::enqueue_gdn_crossing_layer_conv(
                        replay,
                        gdn_layer_index,
                        conv,
                        weights,
                        params,
                    )
                    .and_then(|()| {
                        Self::enqueue_gdn_crossing_commit_pass(
                            replay,
                            qkv_width,
                            token_count,
                            delta_rule_states,
                            chunk_coefficients,
                            SlottedSequences {
                                token_starts: ws.verify_crossing_token_starts,
                                token_counts: ws.verify_crossing_pass0_counts,
                                sequence_slots: ws.verify_crossing_slots,
                                sequence_count: crossing_count,
                            },
                        )
                    })
                    .and_then(|()| {
                        pass1_count.map_or(Ok(()), |pass1_seq_count| {
                            Self::enqueue_gdn_crossing_commit_pass(
                                replay,
                                qkv_width,
                                token_count,
                                delta_rule_states,
                                chunk_coefficients,
                                SlottedSequences {
                                    token_starts: ws.verify_crossing_pass1_starts,
                                    token_counts: ws.verify_crossing_pass1_counts,
                                    sequence_slots: ws.verify_crossing_pass1_slots,
                                    sequence_count: pass1_seq_count,
                                },
                            )
                        })
                    })
                },
            )
    }

    fn enqueue_mtp_chain_tail_graph(
        &mut self,
        bucket_size: NonZeroU32,
        chain_depth: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ple_fp8_weight_scale = self.host_ple_table.fp8_weight_scale();
        let chain_round = build_mtp_chain_graph_round(bucket_size);
        let key = MtpChainGraphKey {
            bucket_size,
            chain_depth,
        };
        let kernels = &self.kernels;
        let stream = &self.compute_stream;
        let dimensions = &self.dimensions;
        let capacity = &self.capacity;
        let weights = &self.weights;
        let pools = &self.pools;

        self.decode_graphs
            .launch_mtp_chain_or_capture(device, stream, key, || {
                let forward_ctx = ForwardContext {
                    kernels,
                    stream,
                    ple_fp8_weight_scale,
                    dimensions,
                    capacity,
                    weights,
                    pools,
                    vocabulary_token_bits: pools.vocabulary_token_bits,
                    round: &chain_round,
                    compute_token_count: bucket_size,
                };
                (1..chain_depth.get()).try_for_each(|step_index| {
                    forward_ctx.enqueue_mtp_forward().and_then(|()| {
                        enqueue_mtp_chain_advance_on_stream(
                            kernels,
                            stream,
                            dimensions,
                            pools,
                            &MtpChainAdvanceParams {
                                bucket_size,
                                input_hyper_row_count: bucket_size,
                                step_index,
                                advance_for_next_step: step_index.saturating_add(1)
                                    < chain_depth.get(),
                            },
                        )
                    })
                })
            })
    }

    fn enqueue_mtp_draft_chain_initial_step(
        &mut self,
        initial_step_round: &PreparedRound,
        single_use_token_ids: &[u32],
        bucket_size: NonZeroU32,
        token_bucket: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ple_fp8_weight_scale = self.host_ple_table.fp8_weight_scale();
        self.pools
            .upload_round_metadata_async(device, &self.compute_stream, initial_step_round)
            .and_then(|()| {
                self.pools.upload_mtp_chain_single_use_token_ids_async(
                    device,
                    &self.compute_stream,
                    single_use_token_ids,
                )
            })
            .and_then(|()| {
                let kernels = &self.kernels;
                let stream = &self.compute_stream;
                let dimensions = &self.dimensions;
                let capacity = &self.capacity;
                let weights = &self.weights;
                let pools = &self.pools;
                let key = MtpChainInitialGraphKey {
                    sequence_bucket_size: bucket_size,
                    token_bucket_size: token_bucket,
                };
                self.decode_graphs
                    .launch_mtp_chain_initial_or_capture(device, stream, key, || {
                        let forward_ctx = ForwardContext {
                            kernels,
                            stream,
                            ple_fp8_weight_scale,
                            dimensions,
                            capacity,
                            weights,
                            pools,
                            vocabulary_token_bits: pools.vocabulary_token_bits,
                            round: initial_step_round,
                            compute_token_count: token_bucket,
                        };
                        Self::enqueue_mtp_gather_slot_hyper_states(
                            kernels,
                            stream,
                            pools,
                            bucket_size,
                            token_bucket,
                        )
                        .and_then(|()| forward_ctx.enqueue_mtp_forward())
                        .and_then(|()| {
                            enqueue_mtp_chain_advance_on_stream(
                                kernels,
                                stream,
                                dimensions,
                                pools,
                                &MtpChainAdvanceParams {
                                    bucket_size,
                                    input_hyper_row_count: token_bucket,
                                    step_index: 0,
                                    advance_for_next_step: true,
                                },
                            )
                        })
                    })
            })
    }

    fn enqueue_mtp_draft_forward(
        &mut self,
        mtp_round: &mut PreparedRound,
    ) -> Result<(), Qwen4CudaBackendError> {
        let mtp_graph_key = mtp_draft_graph_key_for_round(mtp_round, &self.decode_graphs);
        if let Some(key) = mtp_graph_key {
            mtp_round.pad_for_mtp_draft_bucket(
                key.bucket_size,
                self.pools.dummy_active_slot,
                self.pools.dummy_kv_page,
            );
        }
        let device = self.kernels.device();
        self.pools
            .upload_round_metadata_async(device, &self.compute_stream, mtp_round)
            .and_then(|()| {
                let forward_ctx = ForwardContext {
                    kernels: &self.kernels,
                    stream: &self.compute_stream,
                    ple_fp8_weight_scale: self.host_ple_table.fp8_weight_scale(),
                    dimensions: &self.dimensions,
                    capacity: &self.capacity,
                    weights: &self.weights,
                    pools: &self.pools,
                    vocabulary_token_bits: self.pools.vocabulary_token_bits,
                    round: mtp_round,
                    compute_token_count: mtp_round.token_count,
                };
                match mtp_graph_key {
                    Some(key) => self.decode_graphs.launch_mtp_draft_or_capture(
                        device,
                        &self.compute_stream,
                        key,
                        || forward_ctx.enqueue_mtp_forward(),
                    ),
                    None => forward_ctx.enqueue_mtp_forward(),
                }
            })
    }

    fn enqueue_mtp_gather_slot_hyper_states(
        kernels: &KernelFamilies,
        stream: &CudaStream,
        Qwen4DevicePools {
            workspace: ws,
            hyper_state_row_bytes,
            slot_hyper_states,
            total_active_slots,
            dummy_active_slot,
            ..
        }: &Qwen4DevicePools,
        sequence_count: NonZeroU32,
        output_hyper_row_count: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        hyper_state_row_bytes
            .checked_div(size_of::<u32>())
            .and_then(|words| u32::try_from(words).ok())
            .and_then(NonZeroU32::new)
            .zip(NonZeroU32::new(
                Qwen4DevicePools::max_verify_tokens_per_slot(),
            ))
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|(hyper_row_u32_words, slot_stride_rows)| {
                kernels
                    .qwen4_mtp_chain()
                    .enqueue_gather_slot_hyper_states_on_stream(
                        kernels.device(),
                        stream,
                        &GatherSlotHyperStates {
                            slot_hyper_states: *slot_hyper_states,
                            sequence_slots: ws.metadata.sequence_slots,
                            sequence_token_starts: ws.metadata.sequence_token_starts,
                            sequence_token_counts: ws.metadata.sequence_token_counts,
                            output_hyper_states: ws.ple_keys,
                            sequence_count,
                            slot_count: *total_active_slots,
                            dummy_slot: *dummy_active_slot,
                            slot_stride_rows,
                            hyper_row_u32_words,
                            output_hyper_row_count,
                        },
                        DependentLaunch::AtCompletion,
                    )
                    .map_err(Qwen4CudaBackendError::MtpChainKernel)
            })
    }

    fn enqueue_mtp_sync_hyper_state_copies(
        &self,
        slot_idx: usize,
        token_start: u32,
        seg_tokens: u32,
        include_prev_saved: bool,
        skip_pairs: u32,
        mtp_start: u32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let hyper_row_bytes = self.pools.hyper_state_row_bytes;
        let slot_stride = (Qwen4DevicePools::max_verify_tokens_per_slot() as usize)
            .saturating_mul(hyper_row_bytes);
        let dst_row = mtp_start as usize;
        let copy_prev_saved = include_prev_saved && skip_pairs == 0;
        let prev_result = if copy_prev_saved {
            self.copy_region_slice_async(
                self.pools.slot_hyper_states,
                slot_idx.saturating_mul(slot_stride),
                self.pools.workspace.ple_keys,
                dst_row.saturating_mul(hyper_row_bytes),
                hyper_row_bytes,
            )
            .map(|()| dst_row.saturating_add(1))
        } else {
            Ok(dst_row)
        };
        prev_result.and_then(|next_dst_row| {
            let inner_skip = if include_prev_saved {
                skip_pairs.saturating_sub(1)
            } else {
                skip_pairs
            };
            let inner_rows = seg_tokens.saturating_sub(1).saturating_sub(inner_skip) as usize;
            if inner_rows > 0 {
                let src_row = token_start.saturating_add(inner_skip) as usize;
                self.copy_region_slice_async(
                    self.pools.workspace.hyper_states,
                    src_row.saturating_mul(hyper_row_bytes),
                    self.pools.workspace.ple_keys,
                    next_dst_row.saturating_mul(hyper_row_bytes),
                    inner_rows.saturating_mul(hyper_row_bytes),
                )
            } else {
                Ok(())
            }
        })
    }

    fn enqueue_mtp_sync_round(
        &mut self,
        sync_round: &PreparedRound,
        synced_updates: &[SlotMtpSyncedUpdate],
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        self.pools
            .upload_round_metadata_async(device, &self.compute_stream, sync_round)
            .and_then(|()| {
                let forward_ctx = ForwardContext {
                    kernels: &self.kernels,
                    stream: &self.compute_stream,
                    ple_fp8_weight_scale: self.host_ple_table.fp8_weight_scale(),
                    dimensions: &self.dimensions,
                    capacity: &self.capacity,
                    weights: &self.weights,
                    pools: &self.pools,
                    vocabulary_token_bits: self.pools.vocabulary_token_bits,
                    round: sync_round,
                    compute_token_count: sync_round.token_count,
                };
                forward_ctx.enqueue_mtp_sync_kv_only()
            })
            .map(|()| {
                for &SlotMtpSyncedUpdate {
                    slot_idx,
                    synced_len,
                } in synced_updates
                {
                    self.slot_mtp_synced_len
                        .get_mut(slot_idx)
                        .into_iter()
                        .for_each(|entry| *entry = synced_len);
                }
            })
    }

    fn enqueue_non_deferred_mtp_sync(
        &mut self,
        PreparedRound {
            sequence_slots,
            sequence_token_starts,
            sequence_token_counts,
            sequence_past_lengths,
            token_ids,
            ..
        }: &PreparedRound,
        hyper_row_bytes: usize,
        slot_stride: usize,
    ) -> Result<(), Qwen4CudaBackendError> {
        let dummy_slot = self.pools.dummy_active_slot;
        if self.max_speculative_draft_tokens == 0 {
            return Ok(());
        }

        let mut sync_builder = MtpRoundBuilder::new(sequence_slots.len());
        let mut synced_updates: Vec<SlotMtpSyncedUpdate> = Vec::new();
        let mut ring_start_dirty = false;

        sequence_slots
            .iter()
            .zip(sequence_token_starts)
            .zip(sequence_token_counts)
            .zip(sequence_past_lengths)
            .filter(|&(((&slot, _), _), _)| slot != dummy_slot)
            .try_for_each(|(((&slot, &token_start), &seg_tokens), &first_pos)| {
                self.append_non_deferred_mtp_sync_sequence(
                    &mut sync_builder,
                    &mut synced_updates,
                    &mut ring_start_dirty,
                    token_ids,
                    EagerMtpSyncSegment {
                        slot,
                        token_start,
                        token_count: seg_tokens,
                        first_token_position: first_pos,
                    },
                )
                .and_then(|()| {
                    let last_row =
                        token_start.saturating_add(seg_tokens.saturating_sub(1)) as usize;
                    self.copy_region_slice_async(
                        self.pools.workspace.hyper_states,
                        last_row.saturating_mul(hyper_row_bytes),
                        self.pools.slot_hyper_states,
                        (slot as usize).saturating_mul(slot_stride),
                        hyper_row_bytes,
                    )
                })
            })
            .and_then(|()| {
                if ring_start_dirty {
                    let device = self.kernels.device();
                    self.pools.upload_mtp_kv_ring_min_valid_positions_async(
                        device,
                        &self.compute_stream,
                        &self.slot_mtp_kv_ring_min_valid_positions,
                    )
                } else {
                    Ok(())
                }
            })
            .and_then(|()| {
                sync_builder
                    .into_prepared_round()
                    .map_or(Ok(()), |sync_round| {
                        self.enqueue_mtp_sync_round(&sync_round, &synced_updates)
                    })
            })
    }

    fn enqueue_post_round_mtp_sync(
        &mut self,
        round: &mut PreparedRound,
        real_token_count: NonZeroU32,
        real_sequence_count: NonZeroU32,
    ) -> Result<(), Qwen4CudaBackendError> {
        let hyper_row_bytes = self.pools.hyper_state_row_bytes;
        let slot_stride = (Qwen4DevicePools::max_verify_tokens_per_slot() as usize)
            .saturating_mul(hyper_row_bytes);

        if round.defer_history_commit {
            let real_seqs = real_sequence_count.get() as usize;
            let real_tokens = real_token_count.get() as usize;
            return round
                .sequence_slots
                .iter()
                .zip(&round.sequence_token_starts)
                .zip(&round.sequence_token_counts)
                .take(real_seqs)
                .try_for_each(|((&slot, &token_start), &token_count)| {
                    self.copy_region_slice_async(
                        self.pools.workspace.hyper_states,
                        (token_start as usize).saturating_mul(hyper_row_bytes),
                        self.pools.slot_hyper_states,
                        (slot as usize).saturating_mul(slot_stride),
                        (token_count as usize).saturating_mul(hyper_row_bytes),
                    )
                })
                .map(|()| {
                    self.pending_deferred_verify = Some(PendingDeferredVerifyState {
                        token_count: real_token_count,
                        sequence_count: real_sequence_count,
                        sequence_slots: round
                            .sequence_slots
                            .iter()
                            .copied()
                            .take(real_seqs)
                            .collect(),
                        sequence_token_starts: round
                            .sequence_token_starts
                            .iter()
                            .copied()
                            .take(real_seqs)
                            .collect(),
                        sequence_token_counts: round
                            .sequence_token_counts
                            .iter()
                            .copied()
                            .take(real_seqs)
                            .collect(),
                        sequence_past_lengths: round
                            .sequence_past_lengths
                            .iter()
                            .copied()
                            .take(real_seqs)
                            .collect(),
                        token_ids: round.token_ids.iter().copied().take(real_tokens).collect(),
                        pre_round_prev_two_tokens: round
                            .pre_round_prev_two_tokens
                            .iter()
                            .copied()
                            .take(real_seqs)
                            .collect(),
                        snapshot_saves: mem::take(&mut round.snapshot_saves),
                    });
                });
        }

        self.enqueue_non_deferred_mtp_sync(round, hyper_row_bytes, slot_stride)
    }

    fn enqueue_round_compute(
        &mut self,
        round: &mut PreparedRound,
    ) -> Result<Option<PendingFinalRoundReadout>, Qwen4CudaBackendError> {
        let real_token_count = round.token_count;
        let real_sequence_count = round.sequence_count;
        let graph_key = decode_graph_key_for_round(
            round,
            self.capacity.max_tokens_per_step,
            &self.decode_graphs,
        );
        let graph_plan = if let Some(key) = graph_key {
            let _: bool = round.pad_for_graph_bucket(
                key.sequence_bucket_size,
                key.tokens_per_sequence,
                key.defer_history_commit,
                self.pools.dummy_active_slot,
                self.pools.dummy_kv_page,
            );
            RoundGraphPlan::Decode(key)
        } else {
            let bucket_tokens = self
                .piecewise_mixed_graphs
                .bucket_for_token_count(round.token_count);
            round.pad_token_ids_for_piecewise_bucket(bucket_tokens);
            RoundGraphPlan::PiecewiseMixed(bucket_tokens)
        };

        let device = self.kernels.device();
        self.pools
            .upload_round_metadata_async(device, &self.compute_stream, round)
            .and_then(|()| self.enqueue_slot_preparations(&round.preparations))
            .and_then(|()| self.enqueue_round_forward_graph(round, graph_plan))
            .and_then(|()| self.enqueue_round_readout_copy(round))
            .and_then(|pending_readout| {
                self.enqueue_post_round_mtp_sync(round, real_token_count, real_sequence_count)
                    .and_then(|()| {
                        let saves = mem::take(&mut round.snapshot_saves);
                        self.enqueue_snapshot_saves(&saves)
                    })
                    .map(|()| pending_readout)
            })
            .inspect_err(|_| {
                let device = self.kernels.device();
                let _: Result<(), CudaDriverError> = self.compute_stream.synchronize(device);
                let _: Result<(), CudaDriverError> = self.transfer_stream.synchronize(device);
            })
    }

    fn enqueue_round_forward_graph(
        &mut self,
        round: &PreparedRound,
        graph_plan: RoundGraphPlan,
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let ple_fp8_weight_scale = self.host_ple_table.fp8_weight_scale();
        let ple_fp8_staging = self.pools.workspace.ple_fp8_staging;
        let ple_embeddings = self.pools.workspace.ple_embeddings;
        let compute_token_count = match graph_plan {
            RoundGraphPlan::Decode(_) => round.token_count,
            RoundGraphPlan::PiecewiseMixed(bucket_tokens) => bucket_tokens,
        };
        let forward_ctx = ForwardContext {
            kernels: &self.kernels,
            stream: &self.compute_stream,
            ple_fp8_weight_scale,
            dimensions: &self.dimensions,
            capacity: &self.capacity,
            weights: &self.weights,
            pools: &self.pools,
            vocabulary_token_bits: self.pools.vocabulary_token_bits,
            round,
            compute_token_count,
        };
        let host_ple_table = &mut self.host_ple_table;
        let transfer_stream = &self.transfer_stream;
        let compute_stream = &self.compute_stream;
        let ple_ready_event = &self.ple_ready_event;
        let mut gather_and_wait_ple = || {
            host_ple_table
                .gather_and_enqueue_h2d(
                    device,
                    transfer_stream,
                    ple_ready_event,
                    &ple_fp8_staging,
                    &ple_embeddings,
                    &round.ple_row_ids,
                )
                .and_then(|()| {
                    compute_stream
                        .wait_event(device, ple_ready_event)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                })
        };
        match graph_plan {
            RoundGraphPlan::Decode(key) => self.decode_graphs.launch_pre_post_ple_or_capture(
                device,
                &self.compute_stream,
                key,
                || forward_ctx.enqueue_pre_ple(),
                gather_and_wait_ple,
                || forward_ctx.enqueue_post_ple(),
            ),
            RoundGraphPlan::PiecewiseMixed(bucket_tokens) => {
                let segment_count = self.weights.layers.len().saturating_add(2);
                self.piecewise_mixed_graphs.execute_or_capture(
                    device,
                    &self.compute_stream,
                    bucket_tokens,
                    round.defer_history_commit,
                    segment_count,
                    |piece| forward_ctx.enqueue_piecewise_forward(piece, &mut gather_and_wait_ple),
                )
            }
        }
    }

    fn enqueue_round_readout_copy(
        &mut self,
        PreparedRound {
            readout_kind,
            readout_destinations,
            selected_readout_destinations,
            selected_logit_union_token_ids,
            ..
        }: &mut PreparedRound,
    ) -> Result<Option<PendingFinalRoundReadout>, Qwen4CudaBackendError> {
        let device = self.kernels.device();
        let has_standard = *readout_kind != RoundReadoutKind::None;
        let has_selected = !selected_readout_destinations.is_empty();
        if !has_standard && !has_selected {
            return Ok(None);
        }

        let standard_copy = match *readout_kind {
            RoundReadoutKind::None => Ok((None, 0)),
            RoundReadoutKind::HighestLogit => {
                let byte_count = readout_destinations
                    .len()
                    .saturating_mul(HighestVocabularyLogitRow::row_byte_count());
                self.compute_stream
                    .copy_device_to_pinned_host_async(
                        device,
                        &self.pools.workspace.highest_logits,
                        0,
                        &mut self.pools.pinned_host_staging,
                        self.pools.pinned_readout_offset_bytes,
                        byte_count,
                    )
                    .map_err(Qwen4CudaBackendError::CudaDriver)
                    .map(|()| (Some(PendingReadoutKind::HighestLogit), byte_count))
            }
            RoundReadoutKind::GpuSampled => {
                let byte_count = readout_destinations
                    .len()
                    .saturating_mul(SAMPLED_LOGIT_RECORD_BYTE_COUNT);
                self.compute_stream
                    .copy_device_to_pinned_host_async(
                        device,
                        &self.pools.workspace.sampled_logit_records,
                        0,
                        &mut self.pools.pinned_host_staging,
                        self.pools.pinned_readout_offset_bytes,
                        byte_count,
                    )
                    .map_err(Qwen4CudaBackendError::CudaDriver)
                    .map(|()| (Some(PendingReadoutKind::GpuSampled), byte_count))
            }
            RoundReadoutKind::FullLogits => {
                let byte_count = readout_destinations
                    .len()
                    .saturating_mul(self.dimensions.vocabulary_size.get() as usize)
                    .saturating_mul(size_of::<f32>());
                self.compute_stream
                    .copy_device_to_pinned_host_async(
                        device,
                        &self.pools.workspace.logits_f32,
                        0,
                        &mut self.pools.pinned_host_staging,
                        self.pools.pinned_readout_offset_bytes,
                        byte_count,
                    )
                    .map_err(Qwen4CudaBackendError::CudaDriver)
                    .map(|()| (Some(PendingReadoutKind::FullLogits), byte_count))
            }
        };

        standard_copy.and_then(|(pending_kind, standard_byte_count)| {
            let selected_copy = if has_selected {
                let aligned_column_count = selected_logit_union_token_ids.len();
                let byte_count = selected_readout_destinations
                    .len()
                    .saturating_mul(aligned_column_count)
                    .saturating_mul(size_of::<f32>());
                self.compute_stream
                    .copy_device_to_pinned_host_async(
                        device,
                        &self.pools.workspace.selected_logits_f32,
                        0,
                        &mut self.pools.pinned_host_staging,
                        self.pools.pinned_selected_readout_offset_bytes,
                        byte_count,
                    )
                    .map_err(Qwen4CudaBackendError::CudaDriver)
                    .map(|()| {
                        Some(PendingSelectedRoundReadout {
                            destinations: mem::take(selected_readout_destinations),
                            aligned_column_count,
                            byte_count,
                        })
                    })
            } else {
                Ok(None)
            };

            selected_copy.map(|selected| {
                Some(PendingFinalRoundReadout {
                    readout_kind: pending_kind,
                    readout_destinations: mem::take(readout_destinations),
                    byte_count: standard_byte_count,
                    selected,
                })
            })
        })
    }

    fn enqueue_slot_preparations(
        &mut self,
        preparations: &[SlotPreparation],
    ) -> Result<(), Qwen4CudaBackendError> {
        self.sync_slot_mtp_lengths_for_preparations(preparations)
            .and_then(|()| {
                let device = self.kernels.device();
                let ple_slot_bytes = self.pools.ple_slot_bytes;
                let qsa_tail_slot_bytes = self.pools.qsa_tail_slot_bytes;
                let hyper_slot_bytes = self.pools.hyper_state_row_bytes;
                let slot_hyper_stride = (Qwen4DevicePools::max_verify_tokens_per_slot() as usize)
                    .saturating_mul(hyper_slot_bytes);
                let persistent_count = self.pools.persistent_page_count;

                preparations.iter().try_for_each(|prep| match prep {
                    SlotPreparation::Zero {
                        slot,
                        recurrent_state_pages,
                    } => recurrent_state_pages
                        .iter()
                        .take(persistent_count)
                        .try_for_each(|&page_id| {
                            self.pools
                                .unified_page_region(page_id)
                                .and_then(|page_region| {
                                    self.compute_stream
                                        .zero_memory_async(device, &page_region)
                                        .map_err(Qwen4CudaBackendError::CudaDriver)
                                })
                        })
                        .and_then(|()| {
                            self.pools
                                .ple_conv_states
                                .sub_region(
                                    (*slot as usize).saturating_mul(ple_slot_bytes),
                                    ple_slot_bytes,
                                )
                                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                                .and_then(|ple_region| {
                                    self.compute_stream
                                        .zero_memory_async(device, &ple_region)
                                        .map_err(Qwen4CudaBackendError::CudaDriver)
                                })
                        })
                        .and_then(|()| {
                            self.pools.qsa_tail_states.iter().try_for_each(|tail_pool| {
                                tail_pool
                                    .sub_region(
                                        (*slot as usize).saturating_mul(qsa_tail_slot_bytes),
                                        qsa_tail_slot_bytes,
                                    )
                                    .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                                    .and_then(|tail_region| {
                                        self.compute_stream
                                            .zero_memory_async(device, &tail_region)
                                            .map_err(Qwen4CudaBackendError::CudaDriver)
                                    })
                            })
                        })
                        .and_then(|()| {
                            self.pools
                                .slot_hyper_states
                                .sub_region(
                                    (*slot as usize).saturating_mul(slot_hyper_stride),
                                    hyper_slot_bytes,
                                )
                                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                                .and_then(|hyper_region| {
                                    self.compute_stream
                                        .zero_memory_async(device, &hyper_region)
                                        .map_err(Qwen4CudaBackendError::CudaDriver)
                                })
                        }),
                    SlotPreparation::CopyFromSnapshot {
                        destination_slot,
                        destination_pages,
                        snapshot_pages,
                    } => self
                        .enqueue_copy_persistent_pages(snapshot_pages, destination_pages)
                        .and_then(|()| {
                            self.enqueue_copy_slot_side_states(
                                *destination_slot,
                                snapshot_pages,
                                false,
                            )
                        }),
                })
            })
    }

    fn enqueue_snapshot_saves(
        &mut self,
        saves: &[SnapshotSaveOp],
    ) -> Result<(), Qwen4CudaBackendError> {
        saves.iter().try_for_each(
            |SnapshotSaveOp {
                 source_slot,
                 source_pages,
                 snapshot_pages,
             }| {
                snapshot_pages
                    .first()
                    .and_then(|&first_snap_page| {
                        self.slot_mtp_synced_len
                            .get(*source_slot as usize)
                            .copied()
                            .map(|slot_synced| (first_snap_page, slot_synced))
                    })
                    .into_iter()
                    .for_each(|(first_snap_page, slot_synced)| {
                        self.snapshot_mtp_synced_len
                            .get_mut(first_snap_page as usize)
                            .into_iter()
                            .for_each(|snap_synced| *snap_synced = slot_synced);
                    });
                self.enqueue_copy_persistent_pages(source_pages, snapshot_pages)
                    .and_then(|()| {
                        self.enqueue_copy_slot_side_states(*source_slot, snapshot_pages, true)
                    })
            },
        )
    }

    fn finish_mtp_chain_readback(
        &mut self,
        sequences: &[MtpDraftChainSequence],
        bucket_size: NonZeroU32,
        chain_depth: NonZeroU32,
    ) -> Result<MtpDraftChainOutput, Qwen4CudaBackendError> {
        for MtpDraftChainSequence {
            initial_step:
                MtpDraftSequence {
                    sequence_slot,
                    first_mtp_position,
                    token_ids,
                    ..
                },
            ..
        } in sequences
        {
            let tok_u32 = u32::try_from(token_ids.len()).unwrap_or(0);
            self.slot_mtp_synced_len
                .get_mut(*sequence_slot as usize)
                .into_iter()
                .for_each(|synced| {
                    *synced = first_mtp_position.saturating_add(tok_u32);
                });
        }
        let device = self.kernels.device();
        let bucket_len = bucket_size.get() as usize;
        let depth_len = chain_depth.get() as usize;
        let byte_count = depth_len
            .saturating_mul(bucket_len)
            .saturating_mul(SAMPLED_LOGIT_RECORD_BYTE_COUNT);
        let readout_offset = self.pools.pinned_readout_offset_bytes;
        let src = self.pools.workspace.mtp_chain_sampled_records;
        self.compute_stream
            .copy_device_to_pinned_host_async(
                device,
                &src,
                0,
                &mut self.pools.pinned_host_staging,
                readout_offset,
                byte_count,
            )
            .and_then(|()| self.compute_stream.synchronize(device))
            .map_err(Qwen4CudaBackendError::CudaDriver)
            .and_then(|()| {
                self.pools
                    .pinned_host_staging
                    .as_slice()
                    .get(readout_offset..readout_offset.saturating_add(byte_count))
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .and_then(|bytes| {
                        decode_mtp_chain_outputs(bytes, sequences.len(), bucket_len, depth_len)
                    })
            })
    }

    fn finish_round_readout(
        &self,
        pending_readout: Option<PendingFinalRoundReadout>,
        outputs: &mut [SequenceReadoutOutput],
    ) -> Result<(), Qwen4CudaBackendError> {
        let device = self.kernels.device();
        self.compute_stream
            .synchronize(device)
            .map_err(Qwen4CudaBackendError::CudaDriver)
            .and_then(|()| match pending_readout {
                None => Ok(()),
                Some(PendingFinalRoundReadout {
                    readout_kind,
                    readout_destinations,
                    byte_count,
                    selected,
                }) => {
                    let standard_res = readout_kind.map_or(Ok(()), |kind| {
                        let readout_offset = self.pools.pinned_readout_offset_bytes;
                        self.pools
                            .pinned_host_staging
                            .as_slice()
                            .get(readout_offset..readout_offset.saturating_add(byte_count))
                            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                            .and_then(|bytes| match kind {
                                PendingReadoutKind::HighestLogit => {
                                    Self::decode_highest_logit_outputs(
                                        bytes,
                                        &readout_destinations,
                                        outputs,
                                    )
                                }
                                PendingReadoutKind::GpuSampled => Self::decode_gpu_sampled_outputs(
                                    bytes,
                                    &readout_destinations,
                                    outputs,
                                ),
                                PendingReadoutKind::FullLogits => self.decode_full_logit_outputs(
                                    bytes,
                                    &readout_destinations,
                                    outputs,
                                ),
                            })
                    });
                    standard_res.and_then(|()| {
                        selected.map_or(
                            Ok(()),
                            |PendingSelectedRoundReadout {
                                 destinations,
                                 aligned_column_count,
                                 byte_count: selected_byte_count,
                             }| {
                                let selected_offset =
                                    self.pools.pinned_selected_readout_offset_bytes;
                                self.pools
                                    .pinned_host_staging
                                    .as_slice()
                                    .get(
                                        selected_offset
                                            ..selected_offset.saturating_add(selected_byte_count),
                                    )
                                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                    .and_then(|bytes| {
                                        Self::decode_selected_logit_outputs(
                                            bytes,
                                            &destinations,
                                            aligned_column_count,
                                            outputs,
                                        )
                                    })
                            },
                        )
                    })
                }
            })
            .inspect_err(|_| {
                let _: Result<(), CudaDriverError> = self.transfer_stream.synchronize(device);
            })
    }

    fn sync_slot_mtp_lengths_for_preparations(
        &mut self,
        preparations: &[SlotPreparation],
    ) -> Result<(), Qwen4CudaBackendError> {
        if preparations.is_empty() {
            return Ok(());
        }
        for prep in preparations {
            match prep {
                SlotPreparation::Zero { slot, .. } => {
                    let slot_idx = *slot as usize;
                    self.slot_mtp_synced_len
                        .get_mut(slot_idx)
                        .into_iter()
                        .for_each(|synced| *synced = 0);
                    self.slot_mtp_kv_ring_min_valid_positions
                        .get_mut(slot_idx)
                        .into_iter()
                        .for_each(|ring_start| *ring_start = 0);
                }
                SlotPreparation::CopyFromSnapshot {
                    destination_slot,
                    snapshot_pages,
                    ..
                } => {
                    let slot_idx = *destination_slot as usize;
                    snapshot_pages
                        .first()
                        .and_then(|&first_snap_page| {
                            self.snapshot_mtp_synced_len.get(first_snap_page as usize)
                        })
                        .copied()
                        .into_iter()
                        .for_each(|snap_synced| {
                            self.slot_mtp_synced_len
                                .get_mut(slot_idx)
                                .into_iter()
                                .for_each(|slot_synced| *slot_synced = snap_synced);
                            self.slot_mtp_kv_ring_min_valid_positions
                                .get_mut(slot_idx)
                                .into_iter()
                                .for_each(|ring_start| {
                                    *ring_start = snap_synced.saturating_add(1);
                                });
                        });
                }
            }
        }
        let device = self.kernels.device();
        self.pools.upload_mtp_kv_ring_min_valid_positions_async(
            device,
            &self.compute_stream,
            &self.slot_mtp_kv_ring_min_valid_positions,
        )
    }
}

impl Backend for Qwen4CudaBackend {
    type Error = Qwen4CudaBackendError;
    type PendingStep = PendingQwen4Step;

    fn commit_speculative_verification(
        &mut self,
        commits: &[SpeculativeVerificationCommit],
    ) -> Result<(), Self::Error> {
        let Some(pending) = self.pending_deferred_verify.take() else {
            return if commits.is_empty() {
                Ok(())
            } else {
                Err(Qwen4CudaBackendError::InvalidStep {
                    reason: "no deferred verification step pending to commit",
                })
            };
        };

        let plan = VerifyCommitPlan::build(&pending, commits, &mut self.slot_states)?;
        let device = self.kernels.device();
        plan.upload_to_device(device, &self.compute_stream, &mut self.pools)
            .and_then(|()| {
                let crossing_count = u32::try_from(plan.crossing_slots.len())
                    .ok()
                    .and_then(NonZeroU32::new);
                let pass1_count = u32::try_from(plan.crossing_pass1_slots.len())
                    .ok()
                    .and_then(NonZeroU32::new);
                let key = VerifyCommitGraphKey {
                    sequence_count: pending.sequence_count,
                    token_count: pending.token_count,
                    gdn_chunk_crossings: crossing_count.map_or(0, NonZeroU32::get),
                    gdn_crossing_pass1_sequences: pass1_count.map_or(0, NonZeroU32::get),
                };
                let replay = GdnReplayContext {
                    kernels: &self.kernels,
                    stream: &self.compute_stream,
                    dimensions: &self.dimensions,
                    pools: &self.pools,
                };
                let weights = &self.weights;
                self.decode_graphs.launch_verify_commit_or_capture(
                    device,
                    replay.stream,
                    key,
                    || {
                        let (replay_res, conv_counts) = if let Some(crossing_nz) = crossing_count {
                            (
                                Self::enqueue_gdn_crossing_commit_replay(
                                    &replay,
                                    weights,
                                    pending.token_count,
                                    crossing_nz,
                                    pass1_count,
                                ),
                                replay.pools.workspace.verify_conv_accepted_counts,
                            )
                        } else {
                            (Ok(()), replay.pools.workspace.verify_accepted_counts)
                        };
                        replay_res.and_then(|()| {
                            Self::enqueue_commit_deferred_history_kernels(
                                replay.kernels,
                                replay.stream,
                                replay.dimensions,
                                replay.pools,
                                &pending,
                                conv_counts,
                            )
                        })
                    },
                )
            })
            .and_then(|()| self.enqueue_snapshot_saves(&pending.snapshot_saves))
    }

    fn complete_step(
        &mut self,
        PendingQwen4Step {
            mut outputs,
            final_readout,
        }: Self::PendingStep,
    ) -> Result<BackendStepOutput, Self::Error> {
        self.finish_round_readout(final_readout, &mut outputs)
            .map(|()| BackendStepOutput { sequences: outputs })
    }

    fn embedding_row_count(&self) -> u32 {
        self.dimensions.vocabulary_size.get()
    }

    fn enqueue_step(&mut self, step: &BackendStep) -> Result<Self::PendingStep, Self::Error> {
        PreparedStepRounds::plan(
            step,
            &self.dimensions,
            &self.capacity,
            self.pools.kv_pages_per_recurrent_state.get() as usize,
            &self.ngram_hash,
            &mut self.slot_states,
            &mut self.snapshot_prev_two,
        )
        .and_then(|PreparedStepRounds { mut rounds }| {
            let mut outputs: Vec<SequenceReadoutOutput> = step
                .sequences
                .iter()
                .map(|_| SequenceReadoutOutput {
                    vectors: Vec::new(),
                    highest_vocabulary_logits: Vec::new(),
                    sampled_token_logits: Vec::new(),
                    selected_token_logit_rows: Vec::new(),
                })
                .collect();
            let last_round = rounds.pop();
            rounds
                .into_iter()
                .try_for_each(|mut round| {
                    self.enqueue_round_compute(&mut round)
                        .and_then(|pending| self.finish_round_readout(pending, &mut outputs))
                })
                .and_then(|()| {
                    last_round.map_or(Ok(None), |mut round| self.enqueue_round_compute(&mut round))
                })
                .map(|final_readout| PendingQwen4Step {
                    outputs,
                    final_readout,
                })
        })
    }

    fn max_selected_logit_columns(&self) -> usize {
        Self::selected_logit_column_capacity(self.dimensions.vocabulary_size)
    }

    fn max_speculative_draft_tokens(&self) -> u32 {
        self.max_speculative_draft_tokens
    }

    fn profile(&self) -> BackendProfile {
        self.profile
    }

    fn run_mtp_draft_chain(
        &mut self,
        sequences: &[MtpDraftChainSequence],
        chain_depth: NonZeroU32,
    ) -> Result<Option<MtpDraftChainOutput>, Self::Error> {
        let max_verify = Qwen4DevicePools::max_verify_tokens_per_slot();
        if !is_mtp_draft_chain_eligible(
            sequences,
            chain_depth,
            self.capacity.max_tokens_per_step,
            max_verify,
        ) {
            return Ok(None);
        }
        let Some(bucket_size) = u32::try_from(sequences.len())
            .ok()
            .and_then(NonZeroU32::new)
            .and_then(|count| self.decode_graphs.bucket_for_batch_size(count))
        else {
            return Ok(None);
        };

        self.build_mtp_chain_initial_step(sequences, bucket_size)
            .and_then(
                |PreparedMtpChainInitialStep {
                     round: initial_step_round,
                     single_use_token_ids,
                     token_bucket,
                 }| {
                    self.enqueue_mtp_draft_chain_initial_step(
                        &initial_step_round,
                        &single_use_token_ids,
                        bucket_size,
                        token_bucket,
                    )
                    .and_then(|()| self.enqueue_mtp_chain_tail_graph(bucket_size, chain_depth))
                    .and_then(|()| {
                        self.finish_mtp_chain_readback(sequences, bucket_size, chain_depth)
                    })
                    .map(Some)
                },
            )
    }

    fn run_mtp_draft_step(
        &mut self,
        sequences: &[MtpDraftSequence],
    ) -> Result<Vec<Option<SampledTokenLogit>>, Self::Error> {
        if sequences.is_empty() {
            return Ok(Vec::new());
        }
        let hyper_row_bytes = self.pools.hyper_state_row_bytes;
        let slot_stride = (Qwen4DevicePools::max_verify_tokens_per_slot() as usize)
            .saturating_mul(hyper_row_bytes);

        self.build_mtp_draft_round(sequences)
            .and_then(|mut mtp_round| {
                self.enqueue_mtp_draft_forward(&mut mtp_round)
                    .and_then(|()| {
                        sequences
                            .iter()
                            .zip(&mtp_round.sequence_token_starts)
                            .zip(&mtp_round.sequence_token_counts)
                            .try_for_each(|((seq, &token_start), &seg_tokens)| {
                                let last_row = token_start
                                    .saturating_add(seg_tokens.saturating_sub(1))
                                    as usize;
                                self.copy_region_slice_async(
                                    self.pools.workspace.hyper_states,
                                    last_row.saturating_mul(hyper_row_bytes),
                                    self.pools.slot_hyper_states,
                                    (seq.sequence_slot as usize).saturating_mul(slot_stride),
                                    hyper_row_bytes,
                                )
                                .map(|()| {
                                    if seq.commits_mtp_state {
                                        self.slot_mtp_synced_len
                                            .get_mut(seq.sequence_slot as usize)
                                            .into_iter()
                                            .for_each(|synced| {
                                                *synced = seq
                                                    .first_mtp_position
                                                    .saturating_add(seg_tokens);
                                            });
                                    }
                                })
                            })
                    })
                    .and_then(|()| self.enqueue_round_readout_copy(&mut mtp_round))
                    .and_then(|pending_readout| {
                        let mut results = vec![None; sequences.len()];
                        if pending_readout.is_some() {
                            let mut outputs: Vec<SequenceReadoutOutput> = sequences
                                .iter()
                                .map(|_| SequenceReadoutOutput {
                                    vectors: Vec::new(),
                                    highest_vocabulary_logits: Vec::new(),
                                    sampled_token_logits: Vec::new(),
                                    selected_token_logit_rows: Vec::new(),
                                })
                                .collect();
                            self.finish_round_readout(pending_readout, &mut outputs)
                                .map(|()| {
                                    for (dst, mut seq_out) in results.iter_mut().zip(outputs) {
                                        *dst = seq_out.sampled_token_logits.pop();
                                    }
                                    results
                                })
                        } else {
                            Ok(results)
                        }
                    })
            })
    }

    fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet> {
        &self.vocabulary_token_ids
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::num::NonZeroU32;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
    use mist_backend::sequence_readout_output::SequenceReadoutOutput;
    use mist_device_profile::hardware_capabilities::HardwareCapabilities;
    use mist_serving_capacity_plan::embedding_placement::EmbeddingPlacement;
    use mist_serving_capacity_plan::serving_sla_contract::ServingSlaContract;
    use mist_serving_capacity_plan::startup_execution_planner::StartupExecutionPlanner;
    use mist_serving_capacity_plan::weight_compression::WeightCompression;
    use mist_supported_devices::probed_cuda_device::ProbedCudaDevice;
    use mist_supported_devices::supported_devices::SupportedDevices;
    use mist_token_sampler::highest_logit::HighestLogit;
    use mist_token_sampler::row_sampling_mode::RowSamplingMode;
    use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
    use mist_token_sampler::token_logit::TokenLogit;
    use mist_token_sampler::top_k_top_p_spec::TopKTopPSpec;

    use super::DECODE_GRAPH_POOL_BYTES;
    use super::Qwen4CudaBackend;
    use super::sample_full_logits_on_cpu;
    use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
    use crate::qwen4_device_pools::Qwen4DevicePools;
    use crate::qwen4_device_weights::Qwen4DeviceWeights;
    use crate::qwen4_model_dimensions::Qwen4ModelDimensions;
    use crate::readout_destination::ReadoutDestination;
    use crate::readout_target::ReadoutTarget;
    use crate::unified_pool_sizing::UnifiedPoolSizing;

    fn cc_120_hardware_fixture(
        name: &str,
        total_vram: u64,
        bw_bytes_per_sec: u64,
        sms: u32,
        l2_bytes: u64,
        host_available: u64,
    ) -> HardwareCapabilities {
        let host_total = host_available.saturating_add(4_000_000_000);
        let resolved = SupportedDevices::default()
            .validate_device(ProbedCudaDevice {
                device_name: name,
                compute_capability_major: 12,
                compute_capability_minor: 0,
                total_device_memory_bytes: total_vram,
            })
            .unwrap()
            .resolve_profile(host_total, host_available);
        HardwareCapabilities {
            device_memory_budget_bytes: resolved.device_memory_budget_bytes,
            host_pinned_memory_budget_bytes: resolved.host_pinned_memory_budget_bytes,
            host_total_memory_bytes: host_total,
            host_available_memory_bytes: host_available,
            device_multiprocessor_count: NonZeroU32::new(sms).unwrap(),
            device_memory_bandwidth_bytes_per_second: NonZeroU64::new(bw_bytes_per_sec).unwrap(),
            device_l2_cache_bytes: l2_bytes,
        }
    }

    #[test]
    fn cpu_fallback_sampler_handles_finite_non_finite_and_empty_masks() {
        let vocab = AllowedTokenIdSet::every_token_id_below(NonZeroU32::new(4).unwrap());
        let empty = BTreeSet::new();
        assert!(matches!(
            sample_full_logits_on_cpu(
                vec![0.0, f64::NAN, 1.0, 2.0],
                &vocab,
                None,
                &empty,
                RowSamplingMode::Greedy,
                0,
            ),
            Ok(SampledTokenLogit::NonFinite {
                lowest_non_finite_token_id: 1,
            })
        ));
        assert!(matches!(
            sample_full_logits_on_cpu(Vec::new(), &vocab, None, &empty, RowSamplingMode::Greedy, 0,),
            Err(Qwen4CudaBackendError::InvalidLogits(_))
        ));
        let empty_mask = AllowedTokenIdSet { bit_words: vec![0] };
        assert_eq!(
            sample_full_logits_on_cpu(
                vec![1.0, 2.0, 3.0, 4.0],
                &vocab,
                Some(&empty_mask),
                &empty,
                RowSamplingMode::Greedy,
                0,
            )
            .unwrap(),
            SampledTokenLogit::NoAllowedTokenId
        );
        assert_eq!(
            sample_full_logits_on_cpu(
                vec![0.1, 3.0, 2.5, 0.2],
                &vocab,
                None,
                &empty,
                RowSamplingMode::Greedy,
                5,
            )
            .unwrap(),
            SampledTokenLogit::Sampled(TokenLogit {
                token_id: 1,
                logit: 3.0,
            })
        );
        let spec = TopKTopPSpec::new(0.8, NonZeroU32::new(2).unwrap(), 0.9, 42).unwrap();
        assert!(matches!(
            sample_full_logits_on_cpu(
                vec![0.1, 3.0, 2.5, 0.2],
                &vocab,
                None,
                &empty,
                RowSamplingMode::TopKTopP(spec),
                5,
            )
            .unwrap(),
            SampledTokenLogit::Sampled(TokenLogit {
                token_id: 1 | 2,
                ..
            })
        ));
    }

    #[test]
    fn gpu_sampled_decoder_maps_non_finite_and_empty_highest_logit_targets() {
        let encode_record = |status: u32, token_id: u32, logit: f32| -> [u8; 16] {
            let mut bytes = [0_u8; 16];
            bytes[0..4].copy_from_slice(&status.to_le_bytes());
            bytes[4..8].copy_from_slice(&token_id.to_le_bytes());
            bytes[8..12].copy_from_slice(&logit.to_bits().to_le_bytes());
            bytes
        };
        let mut non_finite_out = vec![SequenceReadoutOutput {
            vectors: Vec::new(),
            highest_vocabulary_logits: Vec::new(),
            sampled_token_logits: Vec::new(),
            selected_token_logit_rows: Vec::new(),
        }];
        Qwen4CudaBackend::decode_gpu_sampled_outputs(
            &encode_record(1, 2, 0.0),
            &[ReadoutDestination {
                step_sequence_index: 0,
                target: ReadoutTarget::HighestLogit,
            }],
            &mut non_finite_out,
        )
        .unwrap();
        assert_eq!(
            non_finite_out.first().unwrap().highest_vocabulary_logits,
            vec![HighestLogit::NonFinite {
                lowest_non_finite_token_id: 2,
            }]
        );

        let mut no_allowed_out = vec![SequenceReadoutOutput {
            vectors: Vec::new(),
            highest_vocabulary_logits: Vec::new(),
            sampled_token_logits: Vec::new(),
            selected_token_logit_rows: Vec::new(),
        }];
        let err = Qwen4CudaBackend::decode_gpu_sampled_outputs(
            &encode_record(2, 0, 0.0),
            &[ReadoutDestination {
                step_sequence_index: 0,
                target: ReadoutTarget::FilteredHighestLogit {
                    disallowed_token_ids: Arc::new(BTreeSet::from([0, 1, 2, 3])),
                },
            }],
            &mut no_allowed_out,
        );
        assert!(matches!(
            err,
            Err(Qwen4CudaBackendError::InvalidStep { .. })
        ));
    }

    #[test]
    fn rtx_5090_budget_derives_valid_qwen4_35b_capacity_within_budget() {
        let rtx_5090_budget = 32_749_125_632_u64;
        let capacity =
            Qwen4CudaBackend::qwen4_35b_a3b_capacity_for_memory_budget(rtx_5090_budget).unwrap();
        let dims = Qwen4ModelDimensions::qwen4_35b_a3b();
        let weights_bytes = Qwen4DeviceWeights::qwen4_35b_a3b_nvfp4_byte_count().unwrap();
        let UnifiedPoolSizing {
            fixed_overhead_bytes,
            page_stride_bytes,
            ..
        } = Qwen4DevicePools::qwen4_35b_a3b_fixed_overhead_and_page_bytes(
            capacity.recurrent_state_slot_count,
            WeightCompression::None,
        )
        .unwrap();
        let pools_bytes = fixed_overhead_bytes.saturating_add(
            u64::from(capacity.kv_page_count.get()).saturating_mul(page_stride_bytes),
        );
        let total = weights_bytes
            .saturating_add(pools_bytes)
            .saturating_add(DECODE_GRAPH_POOL_BYTES);

        assert!(capacity.validate(&dims).is_ok());
        assert!(capacity.recurrent_state_slot_count.get() >= 64);
        assert!(total <= rtx_5090_budget);

        let capped =
            Qwen4CudaBackend::qwen4_35b_a3b_capacity_for_memory_budget_with_max_active_slots(
                rtx_5090_budget,
                NonZeroU32::new(16),
            )
            .unwrap();
        assert!(capped.validate(&dims).is_ok());
        assert_eq!(capped.recurrent_state_slot_count.get(), 16);
        assert_eq!(capped.max_sequences_per_step.get(), 16);
        assert!(capped.kv_page_count.get() > capacity.kv_page_count.get());
    }

    #[test]
    fn startup_execution_planner_selects_optimal_qwen4_35b_plan_for_rtx_5090() {
        let profile = Qwen4CudaBackend::qwen4_35b_a3b_startup_execution_profile().unwrap();
        let planner =
            StartupExecutionPlanner::new(profile, ServingSlaContract::qwen4_interactive());
        let rtx_5090 = HardwareCapabilities {
            device_memory_budget_bytes: 32_749_125_632,
            host_pinned_memory_budget_bytes: 23_622_320_128,
            host_total_memory_bytes: 32_000_000_000,
            host_available_memory_bytes: 28_000_000_000,
            device_memory_bandwidth_bytes_per_second: NonZeroU64::new(1_792_000_000_000).unwrap(),
            device_multiprocessor_count: NonZeroU32::new(170).unwrap(),
            device_l2_cache_bytes: 100_663_296,
        };

        let plan_16 = planner
            .plan(NonZeroU32::new(16).unwrap(), &rtx_5090)
            .unwrap();
        assert_eq!(plan_16.embedding_placement, EmbeddingPlacement::Device);
        assert_eq!(plan_16.weight_compression, WeightCompression::None);
        assert!(plan_16.sla_warning.is_none());

        let plan_32 = planner
            .plan(NonZeroU32::new(32).unwrap(), &rtx_5090)
            .unwrap();
        assert_eq!(
            plan_32.embedding_placement,
            EmbeddingPlacement::MappedPinnedHost
        );
        assert_eq!(plan_32.weight_compression, WeightCompression::None);
        assert!(plan_32.served_context_tokens >= 32_768);
        assert!(plan_32.guaranteed_unshared_tokens_per_slot >= 8_192);
        assert!(plan_32.predicted_decode_millitokens_per_second_per_slot >= 100_000);
        assert!(plan_32.sla_warning.is_none());

        let plan_64 = planner
            .plan(NonZeroU32::new(64).unwrap(), &rtx_5090)
            .unwrap();
        assert_eq!(
            plan_64.embedding_placement,
            EmbeddingPlacement::MappedPinnedHost
        );
        assert_eq!(plan_64.weight_compression, WeightCompression::None);
        let warning_64 = plan_64.sla_warning.unwrap();
        assert_eq!(warning_64.active_slots, 64);
        assert!((32..64).contains(&warning_64.max_sla_compliant_active_slots));
        assert!(plan_64.predicted_decode_millitokens_per_second_per_slot < 100_000);
        assert!(
            planner
                .plan(NonZeroU32::new(200).unwrap(), &rtx_5090)
                .is_err()
        );

        let tight_vram_hw = HardwareCapabilities {
            device_memory_budget_bytes: 24_800_000_000,
            ..rtx_5090
        };
        let plan_2_tight = planner
            .plan(NonZeroU32::new(2).unwrap(), &tight_vram_hw)
            .unwrap();
        assert_eq!(
            plan_2_tight.embedding_placement,
            EmbeddingPlacement::MappedPinnedHost
        );
        assert_eq!(
            plan_2_tight.weight_compression,
            WeightCompression::Dfloat11StaticBf16
        );
        assert!(plan_2_tight.sla_warning.is_none());
    }

    #[test]
    fn startup_execution_planner_plans_gb202_workstation_and_server_gpus() {
        let profile = Qwen4CudaBackend::qwen4_35b_a3b_startup_execution_profile().unwrap();
        let planner =
            StartupExecutionPlanner::new(profile, ServingSlaContract::qwen4_interactive());

        let pro_6000_ws = cc_120_hardware_fixture(
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            101_200_000_000,
            1_792_000_000_000,
            188,
            128 * 1024 * 1024,
            64_000_000_000,
        );
        let plan_6000_ws = planner
            .plan_for_requested_or_max_active_slots(None, &pro_6000_ws)
            .unwrap();
        assert!(plan_6000_ws.active_slots.get() >= 35);
        assert_eq!(plan_6000_ws.embedding_placement, EmbeddingPlacement::Device);
        assert_eq!(plan_6000_ws.weight_compression, WeightCompression::None);
        assert!(plan_6000_ws.sla_warning.is_none());

        let pro_6000_srv = cc_120_hardware_fixture(
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            101_200_000_000,
            1_597_000_000_000,
            188,
            128 * 1024 * 1024,
            64_000_000_000,
        );
        let plan_6000_srv = planner
            .plan_for_requested_or_max_active_slots(None, &pro_6000_srv)
            .unwrap();
        assert!((28..35).contains(&plan_6000_srv.active_slots.get()));
        assert_eq!(
            plan_6000_srv.embedding_placement,
            EmbeddingPlacement::Device
        );
        assert_eq!(plan_6000_srv.weight_compression, WeightCompression::None);
        assert!(plan_6000_srv.sla_warning.is_none());

        let pro_5500 = cc_120_hardware_fixture(
            "NVIDIA RTX PRO 5500 Blackwell Workstation Edition",
            88_500_000_000,
            1_398_000_000_000,
            170,
            128 * 1024 * 1024,
            64_000_000_000,
        );
        let plan_5500 = planner
            .plan_for_requested_or_max_active_slots(None, &pro_5500)
            .unwrap();
        assert!((18..=22).contains(&plan_5500.active_slots.get()));
        assert_eq!(plan_5500.embedding_placement, EmbeddingPlacement::Device);
        assert_eq!(plan_5500.weight_compression, WeightCompression::None);
        assert!(plan_5500.sla_warning.is_none());

        for total_vram in [50_600_000_000_u64, 75_900_000_000_u64] {
            let pro_5000 = cc_120_hardware_fixture(
                "NVIDIA RTX PRO 5000 Blackwell",
                total_vram,
                1_344_000_000_000,
                110,
                96 * 1024 * 1024,
                64_000_000_000,
            );
            let plan_5000 = planner
                .plan_for_requested_or_max_active_slots(None, &pro_5000)
                .unwrap();
            assert!((10..=14).contains(&plan_5000.active_slots.get()));
            assert_eq!(plan_5000.embedding_placement, EmbeddingPlacement::Device);
            assert_eq!(plan_5000.weight_compression, WeightCompression::None);
            assert!(plan_5000.sla_warning.is_none());
        }
    }

    #[test]
    fn startup_execution_planner_warns_or_rejects_weaker_cc_120_gpus() {
        let profile = Qwen4CudaBackend::qwen4_35b_a3b_startup_execution_profile().unwrap();
        let planner =
            StartupExecutionPlanner::new(profile, ServingSlaContract::qwen4_interactive());

        for bw in [896_000_000_000_u64, 800_000_000_000_u64] {
            let pro_4500 = cc_120_hardware_fixture(
                "NVIDIA RTX PRO 4500 Blackwell",
                33_730_000_000,
                bw,
                82,
                64 * 1024 * 1024,
                32_000_000_000,
            );
            let auto_4500 = planner
                .plan_for_requested_or_max_active_slots(None, &pro_4500)
                .unwrap();
            assert_eq!(auto_4500.active_slots.get(), 1);
            assert_eq!(
                auto_4500
                    .sla_warning
                    .unwrap()
                    .max_sla_compliant_active_slots,
                0
            );
            let explicit_4500 = planner
                .plan(NonZeroU32::new(8).unwrap(), &pro_4500)
                .unwrap();
            assert_eq!(explicit_4500.active_slots.get(), 8);
            assert!(explicit_4500.sla_warning.is_some());
        }

        let pro_4000 = cc_120_hardware_fixture(
            "NVIDIA RTX PRO 4000 Blackwell",
            25_300_000_000,
            672_000_000_000,
            70,
            48 * 1024 * 1024,
            32_000_000_000,
        );
        let auto_4000 = planner
            .plan_for_requested_or_max_active_slots(None, &pro_4000)
            .unwrap();
        assert_eq!(auto_4000.active_slots.get(), 1);
        assert_eq!(
            auto_4000.embedding_placement,
            EmbeddingPlacement::MappedPinnedHost
        );
        assert_eq!(auto_4000.weight_compression, WeightCompression::None);
        assert!(auto_4000.sla_warning.is_some());

        let explicit_4000 = planner
            .plan(NonZeroU32::new(8).unwrap(), &pro_4000)
            .unwrap();
        assert_eq!(explicit_4000.active_slots.get(), 8);
        assert_eq!(
            explicit_4000.embedding_placement,
            EmbeddingPlacement::MappedPinnedHost
        );
        assert_eq!(
            explicit_4000.weight_compression,
            WeightCompression::Dfloat11StaticBf16
        );
        assert!(explicit_4000.sla_warning.is_some());

        let rtx_5080 = cc_120_hardware_fixture(
            "NVIDIA GeForce RTX 5080",
            16_860_000_000,
            960_000_000_000,
            84,
            64 * 1024 * 1024,
            32_000_000_000,
        );
        assert!(
            planner
                .plan_for_requested_or_max_active_slots(None, &rtx_5080)
                .is_err()
        );
    }

    #[test]
    fn tiny_budget_is_rejected_for_qwen4_35b() {
        assert!(matches!(
            Qwen4CudaBackend::qwen4_35b_a3b_capacity_for_memory_budget(1),
            Err(Qwen4CudaBackendError::InvalidConfiguration { .. })
        ));
    }
}
