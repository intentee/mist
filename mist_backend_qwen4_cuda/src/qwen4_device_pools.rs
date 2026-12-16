use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::num::NonZeroUsize;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_argmax_slice_reduction::highest_vocabulary_logit_row::HighestVocabularyLogitRow;
use mist_cuda_dense_projection_kernels::constants::LINEAR_SCALE_SILU_SPLIT_K_FACTOR;
use mist_cuda_dense_projection_kernels::constants::LINEAR_SCALE_SILU_SPLIT_K_MAX_ROWS;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_pinned_host_allocation::CudaPinnedHostAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::mid_segment_snapshot_saves::MidSegmentSnapshotSaves;
use mist_cuda_logit_sampling_kernels::constants::PASS1_PARTIAL_BYTE_COUNT;
use mist_cuda_logit_sampling_kernels::constants::ROW_SAMPLING_CONFIG_BYTE_COUNT;
use mist_cuda_logit_sampling_kernels::constants::SAMPLED_LOGIT_RECORD_BYTE_COUNT;
use mist_cuda_logit_sampling_kernels::constants::SAMPLING_PASS1_MAX_SPLIT_COUNT;
use mist_cuda_logit_sampling_kernels::row_sampling_config::RowSamplingConfig;
use mist_cuda_qwen4_sparse_attention_kernels::constants::QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K;
use mist_cuda_qwen4_sparse_attention_kernels::constants::QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K_STRIDE_ELEMENTS;
use mist_cuda_routed_experts_kernels::constants::MULTI_BLOCK_EXPERT_GROUPING_MAX_BLOCKS;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_delta_rule_token_gate::delta_rule_token_gate::DeltaRuleTokenGate;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_qwen4_checkpoint_schema::constants::MAX_CONTEXT_TOKENS;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_segment_chunk::segment_chunk::SegmentChunk;
use mist_serving_capacity_plan::embedding_placement::EmbeddingPlacement;
use mist_serving_capacity_plan::weight_compression::WeightCompression;
use mist_token_sampler::row_sampling_mode::RowSamplingMode;

use crate::arena_builder::ArenaBuilder;
use crate::arena_carver::ArenaCarver;
use crate::arena_slice_plan::ArenaSlicePlan;
use crate::gdn_layer_fragment_offsets::GdnLayerFragmentOffsets;
use crate::initialized_device_allocation::InitializedDeviceAllocation;
use crate::page_byte_slice::PageByteSlice;
use crate::prepared_round::PreparedRound;
use crate::qsa_layer_kv_pages::QsaLayerKvPages;
use crate::qsa_layer_page_offsets::QsaLayerPageOffsets;
use crate::qwen4_backend_capacity::Qwen4BackendCapacity;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::qwen4_model_dimensions::Qwen4ModelDimensions;
use crate::readout_destination::ReadoutDestination;
use crate::readout_target::ReadoutTarget;
use crate::round_readout_kind::RoundReadoutKind;
use crate::slot_fragment_binding::SlotFragmentBinding;
use crate::step_metadata_device_regions::StepMetadataDeviceRegions;
use crate::step_workspace_regions::StepWorkspaceRegions;
use crate::unified_fragment_location::UnifiedFragmentLocation;
use crate::unified_page_layout::UnifiedPageLayout;
use crate::unified_pool_sizing::UnifiedPoolSizing;

const METADATA_UPLOAD_SLICE_COUNT: usize = 16;
const METADATA_UPLOAD_RING_SLOTS: usize = 8;
const MAX_VERIFY_TOKENS_PER_SLOT: u32 = 4;
const VERIFY_COMMIT_U32_ARRAY_COUNT: usize = 9;
const MAX_SELECTED_LOGIT_COLUMNS: u32 = 1_184;
const SELECTED_LOGIT_COLUMN_ALIGNMENT: u32 = 16;

const fn selected_logit_column_capacity(vocabulary_size: NonZeroU32) -> u32 {
    let capped = if vocabulary_size.get() < MAX_SELECTED_LOGIT_COLUMNS {
        vocabulary_size.get()
    } else {
        MAX_SELECTED_LOGIT_COLUMNS
    };
    capped
        .div_ceil(SELECTED_LOGIT_COLUMN_ALIGNMENT)
        .saturating_mul(SELECTED_LOGIT_COLUMN_ALIGNMENT)
}

fn initialize_or_free_pinned_allocation<TValue>(
    device: &CudaDevice,
    allocation: CudaPinnedHostAllocation,
    initialize: impl FnOnce() -> Result<TValue, Qwen4CudaBackendError>,
) -> Result<InitializedPinnedAllocation<TValue>, Qwen4CudaBackendError> {
    match initialize() {
        Ok(value) => Ok(InitializedPinnedAllocation { allocation, value }),
        Err(error) => {
            let _: Result<(), _> = allocation.free(device);
            Err(error)
        }
    }
}

fn plan_unified_pool(
    builder: &mut ArenaBuilder,
    dimensions: &Qwen4ModelDimensions,
    &Qwen4BackendCapacity {
        mtp_draft_kv_window_tokens,
        ..
    }: &Qwen4BackendCapacity,
    total_unified_pages: NonZeroU32,
    active_slots: NonZeroU32,
    &UnifiedPageLayout {
        page_stride_bytes,
        fragments_per_slot,
        open_chunk_slot_bytes,
        ..
    }: &UnifiedPageLayout,
) -> Result<UnifiedPoolPlan, Qwen4CudaBackendError> {
    let slots = active_slots.get();
    mtp_draft_kv_window_tokens
        .get()
        .checked_add(MAX_VERIFY_TOKENS_PER_SLOT)
        .and_then(NonZeroU32::new)
        .zip((slots as usize).checked_mul(open_chunk_slot_bytes))
        .zip((total_unified_pages.get() as usize).checked_mul(page_stride_bytes))
        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
        .map(
            |((mtp_kv_ring_capacity, open_chunk_total_bytes), unified_bytes)| {
                let ring_capacity_u32 = mtp_kv_ring_capacity.get();
                let unified_pages_plan = builder.reserve(unified_bytes);
                let open_chunk_arena_plan = builder.reserve(open_chunk_total_bytes);
                let ple_conv_plan = builder.reserve_elements(
                    &[
                        slots,
                        dimensions.ple_conv_state_length(),
                        dimensions.hyper_width(),
                    ],
                    size_of::<u16>(),
                );
                let qsa_layers = dimensions.qsa_layer_count();
                let tail_len = dimensions.indexer_compress_ratio.get().saturating_sub(1);
                let idx_dim = dimensions.indexer_head_dim.get();
                let backbone_qsa_tail_plan = builder
                    .reserve_elements(&[qsa_layers, slots, tail_len, idx_dim], size_of::<u16>());
                let kv_heads = dimensions.full_attention_kv_head_count.get();
                let head_dim = dimensions.full_attention_head_dim.get();
                let mtp_kv_ring_keys_plan = builder.reserve_elements(
                    &[slots, kv_heads, ring_capacity_u32, head_dim],
                    size_of::<u16>(),
                );
                let mtp_kv_ring_values_plan = builder.reserve_elements(
                    &[slots, kv_heads, ring_capacity_u32, head_dim],
                    size_of::<u16>(),
                );
                let mtp_kv_ring_min_valid_positions_plan =
                    builder.reserve_elements(&[slots], size_of::<u32>());
                let slot_hyper_states_plan = builder.reserve_elements(
                    &[slots, MAX_VERIFY_TOKENS_PER_SLOT, dimensions.hyper_width()],
                    size_of::<u16>(),
                );
                let frag_table_plan =
                    builder.reserve_elements(&[slots, fragments_per_slot.get()], size_of::<u64>());

                UnifiedPoolPlan {
                    unified_pages_plan,
                    open_chunk_arena_plan,
                    ple_conv_plan,
                    backbone_qsa_tail_plan,
                    qsa_tail_layer_count: qsa_layers as usize,
                    qsa_tail_layer_bytes: (slots as usize)
                        .saturating_mul(tail_len as usize)
                        .saturating_mul(idx_dim as usize)
                        .saturating_mul(size_of::<u16>()),
                    mtp_kv_ring_capacity,
                    mtp_kv_effective_window: mtp_draft_kv_window_tokens,
                    mtp_kv_ring_keys_plan,
                    mtp_kv_ring_values_plan,
                    mtp_kv_ring_min_valid_positions_plan,
                    slot_hyper_states_plan,
                    frag_table_plan,
                }
            },
        )
}

fn plan_workspace_metadata(
    builder: &mut ArenaBuilder,
    vocabulary_size: NonZeroU32,
    &Qwen4BackendCapacity {
        max_tokens_per_step,
        max_sequences_per_step,
        max_kv_pages_per_sequence,
        ..
    }: &Qwen4BackendCapacity,
    gdn_fragments_per_slot: NonZeroU32,
) -> WorkspaceMetadataPlan {
    let tokens = max_tokens_per_step.get();
    let sequences = max_sequences_per_step.get();
    let pages_per_seq = max_kv_pages_per_sequence.get();
    let max_chunks = tokens.saturating_add(sequences);
    let selected_columns = selected_logit_column_capacity(vocabulary_size);

    let token_ids = builder.reserve_elements(&[tokens], size_of::<u32>());
    let token_slots = builder.reserve_elements(&[tokens], size_of::<u32>());
    let token_positions = builder.reserve_elements(&[tokens], size_of::<u32>());
    let token_page_table_offsets = builder.reserve_elements(&[tokens], size_of::<u32>());
    let page_table_words = sequences.saturating_mul(pages_per_seq).saturating_add(1);
    let page_tables = builder.reserve_elements(&[page_table_words], size_of::<u32>());
    let sequence_slots = builder.reserve_elements(&[sequences], size_of::<u32>());
    let sequence_token_starts = builder.reserve_elements(&[sequences], size_of::<u32>());
    let prefill_sequence_token_starts = builder.reserve_elements(&[sequences], size_of::<u32>());
    let sequence_token_counts = builder.reserve_elements(&[sequences], size_of::<u32>());
    let sequence_past_lengths = builder.reserve_elements(&[sequences], size_of::<u32>());
    let sequence_page_table_offsets = builder.reserve_elements(&[sequences], size_of::<u32>());
    let conv_token_chunks = builder.reserve_elements(&[max_chunks], size_of::<SegmentChunk>());
    let delta_rule_chunks = builder.reserve_elements(&[max_chunks], size_of::<SegmentChunk>());
    let readout_row_indices = builder.reserve_elements(&[tokens], size_of::<u32>());
    let selected_readout_row_indices = builder.reserve_elements(&[tokens], size_of::<u32>());
    let selected_logit_union_token_ids =
        builder.reserve_elements(&[selected_columns], size_of::<u32>());

    let metadata_bytes = selected_logit_union_token_ids
        .byte_offset
        .saturating_add(selected_logit_union_token_ids.byte_count)
        .saturating_sub(token_ids.byte_offset);

    let empty_seq_snap_starts = builder.reserve_elements(&[sequences], size_of::<u32>());
    let empty_seq_snap_counts = builder.reserve_elements(&[sequences], size_of::<u32>());
    let empty_snap_token_counts = builder.reserve_elements(&[1], size_of::<u32>());
    let empty_snap_fragments =
        builder.reserve_elements(&[gdn_fragments_per_slot.get()], size_of::<u64>());

    WorkspaceMetadataPlan {
        metadata_bytes,
        token_ids,
        token_slots,
        token_positions,
        token_page_table_offsets,
        page_tables,
        sequence_slots,
        sequence_token_starts,
        prefill_sequence_token_starts,
        sequence_token_counts,
        sequence_past_lengths,
        sequence_page_table_offsets,
        conv_token_chunks,
        delta_rule_chunks,
        readout_row_indices,
        selected_readout_row_indices,
        selected_logit_union_token_ids,
        empty_seq_snap_starts,
        empty_seq_snap_counts,
        empty_snap_token_counts,
        empty_snap_fragments,
    }
}

fn plan_workspace_attention(
    builder: &mut ArenaBuilder,
    dimensions: &Qwen4ModelDimensions,
    &Qwen4BackendCapacity {
        max_tokens_per_step,
        ..
    }: &Qwen4BackendCapacity,
) -> WorkspaceAttentionPlan {
    let tokens = max_tokens_per_step.get();
    let hidden = dimensions.hidden_size.get();
    let hc_width = dimensions.hyper_width();
    let hc_low = dimensions.hyper_connection_low_rank.get();
    let ple_dim = dimensions.ple_embedding_dim.get();
    let ple_head_dim = dimensions.ple_ngram_head_dim();
    let ple_heads = u32::try_from(PLE_NGRAM_HEAD_COUNT).unwrap_or(16);

    let gdn_qkv_w = dimensions.gdn_qkv_width();
    let gdn_val_w = dimensions.gdn_value_width();
    let gdn_key_w = dimensions.gdn_key_width();
    let gdn_v_heads = dimensions.linear_attention_value_head_count.get();
    let gdn_chunk = DeltaRuleChunkCoefficients::tokens_per_chunk().get();

    let qsa_q_w = dimensions.qsa_query_width();
    let qsa_kv_w = dimensions.qsa_kv_width();
    let qsa_indexer_qk_width = dimensions.qsa_indexer_qk_width();
    let qsa_index_query_width = dimensions
        .indexer_query_head_count
        .get()
        .saturating_mul(dimensions.indexer_head_dim.get());
    let qsa_budget = dimensions.indexer_key_block_budget.get();

    WorkspaceAttentionPlan {
        embedded_rows: builder.reserve_elements(&[tokens, hidden], size_of::<u16>()),
        hyper_states: builder.reserve_elements(&[tokens, hc_width], size_of::<u16>()),
        hyper_normed: builder.reserve_elements(&[tokens, hc_width], size_of::<u16>()),
        hc_silu: builder.reserve_elements(&[tokens, hc_low], size_of::<u16>()),
        hc_silu_split_k_partials: builder.reserve_elements(
            &[
                LINEAR_SCALE_SILU_SPLIT_K_FACTOR,
                tokens.min(LINEAR_SCALE_SILU_SPLIT_K_MAX_ROWS),
                hc_low,
            ],
            size_of::<f32>(),
        ),
        block_input: builder.reserve_elements(&[tokens, hidden], size_of::<u16>()),
        block_output: builder.reserve_elements(&[tokens, hidden], size_of::<u16>()),
        ple_fp8_staging: builder
            .reserve_elements(&[tokens, ple_heads, ple_head_dim], size_of::<u8>()),
        ple_embeddings: builder.reserve_elements(&[tokens, ple_dim], size_of::<u16>()),
        ple_keys: builder.reserve_elements(&[tokens, hc_width], size_of::<u16>()),
        ple_values: builder.reserve_elements(&[tokens, hidden], size_of::<u16>()),
        ple_keys_normed: builder.reserve_elements(&[tokens, hc_width], size_of::<u16>()),
        ple_queries_normed: builder.reserve_elements(&[tokens, hc_width], size_of::<u16>()),
        ple_gated_values: builder.reserve_elements(&[tokens, hc_width], size_of::<u16>()),
        ple_conv_input: builder.reserve_elements(&[tokens, hc_width], size_of::<u16>()),
        gdn_qkv: builder.reserve_elements(&[tokens, gdn_qkv_w], size_of::<u16>()),
        gdn_z: builder.reserve_elements(&[tokens, gdn_val_w], size_of::<u16>()),
        gdn_a: builder.reserve_elements(&[tokens, gdn_v_heads], size_of::<u16>()),
        gdn_b: builder.reserve_elements(&[tokens, gdn_v_heads], size_of::<u16>()),
        gdn_convolved: builder.reserve_elements(&[tokens, gdn_qkv_w], size_of::<u16>()),
        gdn_token_gates: builder
            .reserve_elements(&[tokens, gdn_v_heads], size_of::<DeltaRuleTokenGate>()),
        gdn_norm_q: builder.reserve_elements(&[tokens, gdn_key_w], size_of::<u16>()),
        gdn_norm_k: builder.reserve_elements(&[tokens, gdn_key_w], size_of::<u16>()),
        gdn_residual_weights: builder
            .reserve_elements(&[tokens, gdn_v_heads, gdn_chunk], size_of::<f32>()),
        gdn_query_coefficients: builder
            .reserve_elements(&[tokens, gdn_v_heads, gdn_chunk], size_of::<f32>()),
        gdn_decays_to_chunk_end: builder
            .reserve_elements(&[tokens, gdn_v_heads, gdn_chunk], size_of::<f32>()),
        gdn_decays_since_chunk_start: builder
            .reserve_elements(&[tokens, gdn_v_heads], size_of::<f32>()),
        gdn_heads_out: builder.reserve_elements(&[tokens, gdn_val_w], size_of::<u16>()),
        gdn_gated_out: builder.reserve_elements(&[tokens, gdn_val_w], size_of::<u16>()),
        qsa_q_gate: builder
            .reserve_elements(&[tokens, qsa_q_w.saturating_mul(2)], size_of::<u16>()),
        qsa_k: builder.reserve_elements(&[tokens, qsa_kv_w], size_of::<u16>()),
        qsa_v: builder.reserve_elements(&[tokens, qsa_kv_w], size_of::<u16>()),
        qsa_prepared_q: builder.reserve_elements(&[tokens, qsa_q_w], size_of::<u16>()),
        qsa_gate: builder.reserve_elements(&[tokens, qsa_q_w], size_of::<u16>()),
        qsa_index_qk: builder.reserve_elements(&[tokens, qsa_indexer_qk_width], size_of::<u16>()),
        qsa_index_q: builder.reserve_elements(&[tokens, qsa_index_query_width], size_of::<u16>()),
        qsa_selected_counts: builder.reserve_elements(&[tokens], size_of::<u32>()),
        qsa_selected_indices: builder.reserve_elements(&[tokens, qsa_budget], size_of::<u32>()),
        qsa_split_k_scratch: builder.reserve_elements(
            &[
                tokens,
                dimensions.full_attention_query_head_count.get(),
                QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K,
                QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K_STRIDE_ELEMENTS,
            ],
            size_of::<f32>(),
        ),
        qsa_attn_out: builder.reserve_elements(&[tokens, qsa_q_w], size_of::<u16>()),
    }
}

fn plan_workspace_readout_and_verify(
    builder: &mut ArenaBuilder,
    dimensions: &Qwen4ModelDimensions,
    &Qwen4BackendCapacity {
        max_tokens_per_step,
        max_sequences_per_step,
        logit_readout_row_capacity,
        weight_compression,
        ..
    }: &Qwen4BackendCapacity,
) -> WorkspaceReadoutAndVerifyPlan {
    let tokens = max_tokens_per_step.get();
    let sequences = max_sequences_per_step.get();
    let verify_tokens_u32 = sequences
        .saturating_mul(MAX_VERIFY_TOKENS_PER_SLOT)
        .min(tokens)
        .max(1);
    let verify_token_capacity = NonZeroU32::MIN.saturating_add(verify_tokens_u32.saturating_sub(1));
    let hidden = dimensions.hidden_size.get();
    let logit_rows = logit_readout_row_capacity.get();
    let readout_rows = tokens.max(logit_rows);
    let vocab = dimensions.vocabulary_size.get();
    let selected_columns = selected_logit_column_capacity(dimensions.vocabulary_size);
    let vocab_bit_words = vocab.div_ceil(u32::BITS).max(1);
    let gdn_layers = dimensions.gdn_layer_count();
    let qsa_layers = dimensions.qsa_layer_count();
    let dfloat11_staging_bytes = match weight_compression {
        WeightCompression::None => 0,
        WeightCompression::Dfloat11StaticBf16 => dimensions.dfloat11_staging_byte_count(),
    };

    WorkspaceReadoutAndVerifyPlan {
        verify_token_capacity,
        readout_hidden: builder.reserve_elements(&[readout_rows, hidden], size_of::<u16>()),
        logits_f32: builder.reserve_elements(&[logit_rows, vocab], size_of::<f32>()),
        selected_lm_head_weight: builder
            .reserve_elements(&[selected_columns, hidden], size_of::<u16>()),
        selected_logits_f32: builder
            .reserve_elements(&[readout_rows, selected_columns], size_of::<f32>()),
        highest_logits: builder
            .reserve_elements(&[readout_rows], HighestVocabularyLogitRow::row_byte_count()),
        sampling_row_allowed_bitmasks: builder
            .reserve_elements(&[readout_rows, vocab_bit_words], size_of::<u32>()),
        sampling_row_disallowed_token_ids: builder.reserve_elements(
            &[readout_rows.saturating_mul(64).max(4_096)],
            size_of::<u32>(),
        ),
        sampling_row_configs: builder
            .reserve_elements(&[readout_rows], ROW_SAMPLING_CONFIG_BYTE_COUNT),
        sampling_pass1_partials: builder.reserve_elements(
            &[readout_rows, SAMPLING_PASS1_MAX_SPLIT_COUNT],
            PASS1_PARTIAL_BYTE_COUNT,
        ),
        sampled_logit_records: builder
            .reserve_elements(&[readout_rows], SAMPLED_LOGIT_RECORD_BYTE_COUNT),
        verify_gdn_conv_inputs: builder.reserve_elements(
            &[gdn_layers, verify_tokens_u32, dimensions.gdn_qkv_width()],
            size_of::<u16>(),
        ),
        verify_gdn_a: builder.reserve_elements(
            &[
                gdn_layers,
                verify_tokens_u32,
                dimensions.linear_attention_value_head_count.get(),
            ],
            size_of::<u16>(),
        ),
        verify_gdn_b: builder.reserve_elements(
            &[
                gdn_layers,
                verify_tokens_u32,
                dimensions.linear_attention_value_head_count.get(),
            ],
            size_of::<u16>(),
        ),
        verify_qsa_index_qk: builder.reserve_elements(
            &[
                qsa_layers,
                verify_tokens_u32,
                dimensions.qsa_indexer_qk_width(),
            ],
            size_of::<u16>(),
        ),
        verify_layer_conv_fragments: builder.reserve_elements(&[gdn_layers], size_of::<u32>()),
        verify_commit_u32_block: builder.reserve_elements(
            &[
                u32::try_from(VERIFY_COMMIT_U32_ARRAY_COUNT).unwrap_or(9),
                sequences,
            ],
            size_of::<u32>(),
        ),
        verify_identity_segment_chunks: builder
            .reserve_elements(&[sequences], size_of::<SegmentChunk>()),
        mtp_chain_single_use_token_ids: builder.reserve_elements(&[sequences], size_of::<u32>()),
        mtp_chain_sampled_records: builder.reserve_elements(
            &[MAX_VERIFY_TOKENS_PER_SLOT, sequences],
            SAMPLED_LOGIT_RECORD_BYTE_COUNT,
        ),
        dfloat11_staging: builder.reserve(dfloat11_staging_bytes),
        vocabulary_token_bits: builder.reserve_elements(&[vocab_bit_words], size_of::<u32>()),
    }
}

fn plan_workspace_moe_and_readout(
    builder: &mut ArenaBuilder,
    dimensions: &Qwen4ModelDimensions,
    capacity: &Qwen4BackendCapacity,
    precision: Qwen4CheckpointPrecision,
) -> Result<WorkspaceMoeAndReadoutPlan, Qwen4CudaBackendError> {
    let &Qwen4ModelDimensions {
        hidden_size,
        routed_expert_count,
        active_expert_count,
        routed_expert_intermediate_size,
        shared_expert_intermediate_size,
        ..
    } = dimensions;
    let tokens = capacity.max_tokens_per_step.get();
    let hidden = hidden_size.get();
    let routed_inter = routed_expert_intermediate_size.get();
    let shared_inter = shared_expert_intermediate_size.get();

    capacity
        .max_tokens_per_step
        .checked_mul(active_expert_count)
        .zip(Nvfp4RowBytes::of_input_columns(hidden_size))
        .zip(Nvfp4RowBytes::of_input_columns(
            routed_expert_intermediate_size,
        ))
        .ok_or(Qwen4CudaBackendError::InvalidConfiguration {
            reason: "MoE hidden or intermediate size violates NVFP4 alignment or assignment bounds",
        })
        .map(|((max_assignments, hidden_nvfp4), inter_nvfp4)| {
            let routing = ExpertRouting {
                expert_count: routed_expert_count,
                experts_per_token: active_expert_count,
            };
            let max_tiles = routing.max_tile_count(max_assignments);
            let assigns = max_assignments.get();
            let moe_routed_swiglu_bf16 = match precision {
                Qwen4CheckpointPrecision::Bf16Reference => {
                    builder.reserve_elements(&[assigns, routed_inter], size_of::<u16>())
                }
                Qwen4CheckpointPrecision::Nvfp4Mixed => builder.reserve(0),
            };

            WorkspaceMoeAndReadoutPlan {
                moe_router_logits: builder
                    .reserve_elements(&[tokens, routed_expert_count.get()], size_of::<f32>()),
                moe_token_experts: builder.reserve_elements(&[assigns], size_of::<u32>()),
                moe_routing_weights: builder.reserve_elements(&[assigns], size_of::<f32>()),
                moe_shared_gate_scales: builder.reserve_elements(&[tokens], size_of::<f32>()),
                moe_grouped_row_token_indices: builder
                    .reserve_elements(&[assigns], size_of::<u32>()),
                moe_assignment_grouped_row_indices: builder
                    .reserve_elements(&[assigns], size_of::<u32>()),
                moe_block_histograms: builder.reserve_elements(
                    &[
                        MULTI_BLOCK_EXPERT_GROUPING_MAX_BLOCKS,
                        routed_expert_count.get(),
                    ],
                    size_of::<u32>(),
                ),
                moe_tile_experts: builder.reserve_elements(&[max_tiles], size_of::<u32>()),
                moe_tile_first_rows: builder.reserve_elements(&[max_tiles], size_of::<u32>()),
                moe_tile_row_counts: builder.reserve_elements(&[max_tiles], size_of::<u32>()),
                moe_tile_count: builder.reserve_elements(&[1], size_of::<u32>()),
                moe_quantized_input_packed: builder.reserve_elements(
                    &[tokens, hidden_nvfp4.packed_byte_count().get()],
                    size_of::<u8>(),
                ),
                moe_quantized_input_scales: builder.reserve_elements(
                    &[tokens, hidden_nvfp4.block_scale_byte_count().get()],
                    size_of::<u8>(),
                ),
                moe_routed_gate_up: builder
                    .reserve_elements(&[assigns, routed_inter.saturating_mul(2)], size_of::<u16>()),
                moe_routed_swiglu_bf16,
                moe_routed_swiglu_packed: builder.reserve_elements(
                    &[assigns, inter_nvfp4.packed_byte_count().get()],
                    size_of::<u8>(),
                ),
                moe_routed_swiglu_scales: builder.reserve_elements(
                    &[assigns, inter_nvfp4.block_scale_byte_count().get()],
                    size_of::<u8>(),
                ),
                moe_routed_down: builder.reserve_elements(&[assigns, hidden], size_of::<u16>()),
                moe_routed_combined: builder.reserve_elements(&[tokens, hidden], size_of::<u16>()),
                moe_shared_gate: builder
                    .reserve_elements(&[tokens, shared_inter], size_of::<u16>()),
                moe_shared_up: builder.reserve_elements(&[tokens, shared_inter], size_of::<u16>()),
                moe_shared_swiglu: builder
                    .reserve_elements(&[tokens, shared_inter], size_of::<u16>()),
                moe_shared_out: builder.reserve_elements(&[tokens, hidden], size_of::<u16>()),
                readout: plan_workspace_readout_and_verify(builder, dimensions, capacity),
            }
        })
}

fn plan_pool_counts(
    &Qwen4BackendCapacity {
        kv_page_count,
        recurrent_state_slot_count,
        ..
    }: &Qwen4BackendCapacity,
    kv_pages_per_recurrent_state: NonZeroU32,
) -> Result<PoolSlotCounts, Qwen4CudaBackendError> {
    kv_page_count
        .get()
        .checked_add(1)
        .and_then(|pages| pages.checked_add(kv_pages_per_recurrent_state.get()))
        .and_then(NonZeroU32::new)
        .zip(
            recurrent_state_slot_count
                .get()
                .checked_add(1)
                .and_then(NonZeroU32::new),
        )
        .map(|(total_unified_pages, total_active_slots)| PoolSlotCounts {
            total_unified_pages,
            active_slots: total_active_slots,
        })
        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
}

fn plan_pinned_and_device_sizes(
    &Qwen4BackendCapacity {
        max_sequences_per_step,
        kv_page_count,
        ..
    }: &Qwen4BackendCapacity,
    &UnifiedPageLayout {
        fragments_per_slot,
        page_stride_bytes,
        ..
    }: &UnifiedPageLayout,
    &WorkspaceMetadataPlan { metadata_bytes, .. }: &WorkspaceMetadataPlan,
    &WorkspaceMoeAndReadoutPlan {
        readout:
            WorkspaceReadoutAndVerifyPlan {
                sampling_row_allowed_bitmasks,
                sampling_row_disallowed_token_ids,
                sampling_row_configs,
                logits_f32,
                selected_logits_f32,
                highest_logits,
                sampled_logit_records,
                mtp_chain_single_use_token_ids,
                mtp_chain_sampled_records,
                ..
            },
        ..
    }: &WorkspaceMoeAndReadoutPlan,
    total_device_bytes: usize,
) -> Result<PinnedAndDeviceByteCounts, Qwen4CudaBackendError> {
    let sampling_upload_bytes = sampling_row_allowed_bitmasks
        .byte_count
        .saturating_add(sampling_row_disallowed_token_ids.byte_count)
        .saturating_add(sampling_row_configs.byte_count)
        .saturating_add(mtp_chain_single_use_token_ids.byte_count);
    let readout_bytes = logits_f32
        .byte_count
        .max(highest_logits.byte_count)
        .max(sampled_logit_records.byte_count)
        .max(mtp_chain_sampled_records.byte_count);

    (max_sequences_per_step.get() as usize)
        .checked_mul(fragments_per_slot.get() as usize)
        .and_then(|elements| elements.checked_mul(size_of::<u64>()))
        .and_then(|fragment_bindings_upload_bytes| {
            metadata_bytes
                .checked_add(sampling_upload_bytes)
                .and_then(|bytes| bytes.checked_add(fragment_bindings_upload_bytes))
                .and_then(|bytes| bytes.checked_next_multiple_of(256))
        })
        .and_then(|pinned_upload_slot| {
            (max_sequences_per_step.get() as usize)
                .checked_mul(VERIFY_COMMIT_U32_ARRAY_COUNT)
                .and_then(|words| words.checked_mul(size_of::<u32>()))
                .and_then(|bytes| bytes.checked_next_multiple_of(256))
                .and_then(|verify_commit_bytes| {
                    (kv_page_count.get() as usize)
                        .checked_mul(page_stride_bytes)
                        .and_then(|allocatable_kv_bytes| {
                            pinned_upload_slot
                                .checked_mul(METADATA_UPLOAD_RING_SLOTS)
                                .and_then(|pinned_verify_commit_offset| {
                                    pinned_verify_commit_offset
                                        .checked_add(verify_commit_bytes)
                                        .and_then(|pinned_readout_offset| {
                                            pinned_readout_offset
                                                .checked_add(readout_bytes)
                                                .and_then(|bytes| {
                                                    bytes.checked_next_multiple_of(256)
                                                })
                                                .and_then(|pinned_selected_readout_offset| {
                                                    pinned_selected_readout_offset
                                                        .checked_add(selected_logits_f32.byte_count)
                                                        .and_then(NonZeroUsize::new)
                                                        .map(|pinned_total| {
                                                            PinnedAndDeviceByteCounts {
                                                                fixed_device_overhead:
                                                                    total_device_bytes
                                                                        .saturating_sub(
                                                                            allocatable_kv_bytes,
                                                                        ),
                                                                pinned_upload_slot,
                                                                pinned_verify_commit_offset,
                                                                pinned_readout_offset,
                                                                pinned_selected_readout_offset,
                                                                pinned_total,
                                                            }
                                                        })
                                                })
                                        })
                                })
                        })
                })
        })
        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
}

fn plan_all_pools(
    dimensions: &Qwen4ModelDimensions,
    capacity: &Qwen4BackendCapacity,
    precision: Qwen4CheckpointPrecision,
) -> Result<AllPoolsPlan, Qwen4CudaBackendError> {
    UnifiedPageLayout::plan(dimensions, capacity).and_then(|layout| {
        plan_pool_counts(capacity, layout.kv_pages_per_recurrent_state).and_then(
            |PoolSlotCounts {
                 total_unified_pages,
                 active_slots: total_active_slots,
             }| {
                let mut builder = ArenaBuilder::default();
                plan_unified_pool(
                    &mut builder,
                    dimensions,
                    capacity,
                    total_unified_pages,
                    total_active_slots,
                    &layout,
                )
                .and_then(|unified| {
                    let metadata = plan_workspace_metadata(
                        &mut builder,
                        dimensions.vocabulary_size,
                        capacity,
                        layout.fragments_per_slot,
                    );
                    let attention = plan_workspace_attention(&mut builder, dimensions, capacity);
                    plan_workspace_moe_and_readout(&mut builder, dimensions, capacity, precision)
                        .and_then(|moe_readout| {
                            builder.total_bytes().and_then(|total_device_bytes| {
                                plan_pinned_and_device_sizes(
                                    capacity,
                                    &layout,
                                    &metadata,
                                    &moe_readout,
                                    total_device_bytes,
                                )
                                .map(
                                    |PinnedAndDeviceByteCounts {
                                         fixed_device_overhead,
                                         pinned_upload_slot,
                                         pinned_verify_commit_offset,
                                         pinned_readout_offset,
                                         pinned_selected_readout_offset,
                                         pinned_total,
                                     }| AllPoolsPlan {
                                        total_device_bytes,
                                        fixed_device_overhead_bytes: fixed_device_overhead,
                                        total_unified_pages,
                                        total_active_slots,
                                        pinned_upload_slot_bytes: pinned_upload_slot,
                                        pinned_verify_commit_offset_bytes:
                                            pinned_verify_commit_offset,
                                        pinned_readout_offset_bytes: pinned_readout_offset,
                                        pinned_selected_readout_offset_bytes:
                                            pinned_selected_readout_offset,
                                        pinned_total_bytes: pinned_total,
                                        layout,
                                        unified,
                                        workspace: WorkspacePlan {
                                            metadata,
                                            attention,
                                            moe_readout,
                                        },
                                    },
                                )
                            })
                        })
                })
            },
        )
    })
}

fn encode_slot_fragment_addresses(
    &SlotFragmentAddressLayout {
        unified_base_pointer,
        page_stride_bytes,
        open_chunk_arena_base_pointer,
        open_chunk_slot_bytes,
        fragment_locations,
        open_chunk_fragment_offsets,
    }: &SlotFragmentAddressLayout<'_>,
    slot: u32,
    recurrent_state_pages: &[u32],
    destination: &mut [u8],
) -> Result<(), Qwen4CudaBackendError> {
    let stride = page_stride_bytes as u64;
    let total_fragments = fragment_locations
        .len()
        .saturating_add(open_chunk_fragment_offsets.len());
    let chunks = destination.as_chunks_mut::<8>().0;
    (chunks.len() == total_fragments)
        .then_some(())
        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
        .and_then(|()| {
            chunks
                .split_at_mut_checked(fragment_locations.len())
                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                .and_then(|(persistent_chunks, open_chunks)| {
                    persistent_chunks
                        .iter_mut()
                        .zip(fragment_locations)
                        .try_for_each(
                            |(
                                dst_chunk,
                                &UnifiedFragmentLocation {
                                    page_index,
                                    offset_in_page,
                                },
                            )| {
                                recurrent_state_pages
                                    .get(page_index)
                                    .copied()
                                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                    .map(|physical_page| {
                                        let pointer = unified_base_pointer
                                            .saturating_add(
                                                u64::from(physical_page).saturating_mul(stride),
                                            )
                                            .saturating_add(offset_in_page as u64);
                                        *dst_chunk = pointer.to_le_bytes();
                                    })
                            },
                        )
                        .map(|()| {
                            let slot_open_base = open_chunk_arena_base_pointer.saturating_add(
                                u64::from(slot).saturating_mul(open_chunk_slot_bytes as u64),
                            );
                            for (dst_chunk, &offset_in_slot) in
                                open_chunks.iter_mut().zip(open_chunk_fragment_offsets)
                            {
                                let pointer = slot_open_base.saturating_add(offset_in_slot as u64);
                                *dst_chunk = pointer.to_le_bytes();
                            }
                        })
                })
        })
}

fn carve_qsa_kv_layers(
    unified_pages_region: &CudaDeviceRegion,
    qsa_layer_offsets: &[QsaLayerPageOffsets],
) -> Result<Vec<QsaLayerKvPages>, Qwen4CudaBackendError> {
    let total = unified_pages_region.byte_count;
    qsa_layer_offsets
        .iter()
        .map(
            |&QsaLayerPageOffsets {
                 keys,
                 values,
                 compressed_keys,
             }| {
                unified_pages_region
                    .sub_region(keys, total.saturating_sub(keys))
                    .and_then(|keys_region| {
                        unified_pages_region
                            .sub_region(values, total.saturating_sub(values))
                            .and_then(|values_region| {
                                unified_pages_region
                                    .sub_region(
                                        compressed_keys,
                                        total.saturating_sub(compressed_keys),
                                    )
                                    .map(|compressed_keys_region| QsaLayerKvPages {
                                        keys: keys_region,
                                        values: values_region,
                                        compressed_keys: compressed_keys_region,
                                    })
                            })
                    })
                    .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
            },
        )
        .collect()
}

fn zero_and_seed_initial_pool_memory(
    device: &CudaDevice,
    zero_regions: &[&CudaDeviceRegion],
    seeded_uploads: &[SeededDeviceUpload<'_>],
) -> Result<(), Qwen4CudaBackendError> {
    zero_regions
        .iter()
        .try_for_each(|region| device.zero_memory(region))
        .and_then(|()| {
            seeded_uploads.iter().try_for_each(
                |&SeededDeviceUpload {
                     region,
                     offset,
                     bytes,
                 }| device.copy_to_device(region, offset, bytes),
            )
        })
        .map_err(Qwen4CudaBackendError::CudaDriver)
}

fn carve_qsa_tail_regions(
    backbone_qsa_tail_states: CudaDeviceRegion,
    layer_count: usize,
    layer_bytes: usize,
) -> Result<Vec<CudaDeviceRegion>, Qwen4CudaBackendError> {
    (0..layer_count)
        .map(|layer_index| {
            backbone_qsa_tail_states
                .sub_region(layer_index.saturating_mul(layer_bytes), layer_bytes)
                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
        })
        .collect()
}

fn encode_identity_segment_chunks(region_bytes: usize) -> Vec<u8> {
    let chunk_count =
        u32::try_from(region_bytes.div_euclid(size_of::<SegmentChunk>())).unwrap_or(0);
    (0..chunk_count)
        .flat_map(|sequence| {
            SegmentChunk {
                sequence,
                chunk_of_segment: 0,
            }
            .to_device_words()
        })
        .flat_map(u32::to_le_bytes)
        .collect()
}

fn encode_vocabulary_bitmask_bytes(bit_words: &[u32], vocabulary_size: u32) -> Vec<u8> {
    let required_words = vocabulary_size.div_ceil(u32::BITS).max(1) as usize;
    let mut vocab_words = vec![0_u32; required_words];
    for (dst, &src) in vocab_words.iter_mut().zip(bit_words) {
        *dst = src;
    }
    vocab_words.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn seed_initial_pool_regions(
    device: &CudaDevice,
    dummy_pages_region: &CudaDeviceRegion,
    InitializedPools {
        gdn_open_chunk_arena,
        ple_conv_states,
        backbone_qsa_tail_states,
        mtp_kv_ring_min_valid_positions,
        slot_hyper_states,
        gdn_fragment_addresses,
        vocabulary_token_bits,
        workspace: ws,
        ..
    }: &InitializedPools,
    &InitialPoolSeedUploads {
        dummy_table_offset,
        dummy_address_bytes,
        conv_frag_bytes,
        identity_chunk_bytes,
        vocab_bytes,
    }: &InitialPoolSeedUploads<'_>,
) -> Result<(), Qwen4CudaBackendError> {
    zero_and_seed_initial_pool_memory(
        device,
        &[
            dummy_pages_region,
            gdn_open_chunk_arena,
            ple_conv_states,
            backbone_qsa_tail_states,
            mtp_kv_ring_min_valid_positions,
            slot_hyper_states,
            gdn_fragment_addresses,
            &ws.empty_mid_segment_saves.sequence_snapshot_starts,
            &ws.empty_mid_segment_saves.sequence_snapshot_counts,
            &ws.empty_mid_segment_saves.snapshot_token_counts_in_segment,
            &ws.empty_mid_segment_saves.fragment_addresses,
            &ws.ple_keys,
            &ws.gdn_heads_out,
            &ws.qsa_attn_out,
        ],
        &[
            SeededDeviceUpload {
                region: gdn_fragment_addresses,
                offset: dummy_table_offset,
                bytes: dummy_address_bytes,
            },
            SeededDeviceUpload {
                region: &ws.verify_layer_conv_fragments,
                offset: 0,
                bytes: conv_frag_bytes,
            },
            SeededDeviceUpload {
                region: &ws.verify_identity_segment_chunks,
                offset: 0,
                bytes: identity_chunk_bytes,
            },
            SeededDeviceUpload {
                region: vocabulary_token_bits,
                offset: 0,
                bytes: vocab_bytes,
            },
        ],
    )
}

fn dummy_pages_sub_region(
    unified_pages_region: &CudaDeviceRegion,
    page_stride_bytes: usize,
    dummy_recurrent_pages: &[u32],
) -> Result<CudaDeviceRegion, Qwen4CudaBackendError> {
    dummy_recurrent_pages
        .first()
        .copied()
        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
        .and_then(|first_dummy_page| {
            unified_pages_region
                .sub_region(
                    (first_dummy_page as usize).saturating_mul(page_stride_bytes),
                    dummy_recurrent_pages
                        .len()
                        .saturating_mul(page_stride_bytes),
                )
                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
        })
}

fn initialize_pools(
    device: &CudaDevice,
    arena: &CudaDeviceRegion,
    AllPoolsPlan {
        layout,
        unified,
        workspace: workspace_plan,
        ..
    }: &AllPoolsPlan,
    dummy_active_slot: u32,
    dummy_recurrent_pages: &[u32],
    AllowedTokenIdSet { bit_words }: &AllowedTokenIdSet,
    vocabulary_size: u32,
) -> Result<InitializedPools, Qwen4CudaBackendError> {
    carve_unified_regions(arena, unified, workspace_plan).and_then(
        |CarvedUnifiedRegions {
             unified_pages_region,
             gdn_open_chunk_arena,
             ple_conv_states,
             backbone_qsa_tail_states,
             mtp_kv_ring_keys,
             mtp_kv_ring_values,
             mtp_kv_ring_min_valid_positions,
             slot_hyper_states,
             gdn_fragment_addresses,
             vocabulary_token_bits,
         }| {
            let vocab_bytes = encode_vocabulary_bitmask_bytes(bit_words, vocabulary_size);
            let conv_frag_bytes: Vec<u8> = layout
                .layer_fragments
                .iter()
                .flat_map(|&GdnLayerFragmentOffsets { conv, .. }| conv.to_le_bytes())
                .collect();
            let identity_chunk_bytes = encode_identity_segment_chunks(
                workspace_plan
                    .moe_readout
                    .readout
                    .verify_identity_segment_chunks
                    .byte_count,
            );
            let slot_table_bytes =
                (layout.fragments_per_slot.get() as usize).saturating_mul(size_of::<u64>());
            let mut dummy_address_bytes = vec![0_u8; slot_table_bytes];
            let dummy_table_offset = (dummy_active_slot as usize).saturating_mul(slot_table_bytes);

            carve_qsa_tail_regions(
                backbone_qsa_tail_states,
                unified.qsa_tail_layer_count,
                unified.qsa_tail_layer_bytes,
            )
            .and_then(|qsa_tail_states| {
                carve_qsa_kv_layers(&unified_pages_region, &layout.qsa_layer_offsets).and_then(
                    |kv_layers| {
                        carve_workspace(arena, workspace_plan).and_then(|workspace| {
                            encode_slot_fragment_addresses(
                                &SlotFragmentAddressLayout {
                                    unified_base_pointer: unified_pages_region.device_pointer,
                                    page_stride_bytes: layout.page_stride_bytes,
                                    open_chunk_arena_base_pointer: gdn_open_chunk_arena
                                        .device_pointer,
                                    open_chunk_slot_bytes: layout.open_chunk_slot_bytes,
                                    fragment_locations: &layout.fragment_locations,
                                    open_chunk_fragment_offsets: &layout
                                        .open_chunk_fragment_offsets,
                                },
                                dummy_active_slot,
                                dummy_recurrent_pages,
                                &mut dummy_address_bytes,
                            )
                            .and_then(|()| {
                                dummy_pages_sub_region(
                                    &unified_pages_region,
                                    layout.page_stride_bytes,
                                    dummy_recurrent_pages,
                                )
                            })
                            .and_then(|dummy_pages_region| {
                                let initialized = InitializedPools {
                                    unified_pages_region,
                                    gdn_open_chunk_arena,
                                    kv_layers,
                                    gdn_fragment_addresses,
                                    ple_conv_states,
                                    backbone_qsa_tail_states,
                                    qsa_tail_states,
                                    mtp_kv_ring_keys,
                                    mtp_kv_ring_values,
                                    mtp_kv_ring_min_valid_positions,
                                    slot_hyper_states,
                                    vocabulary_token_bits,
                                    workspace,
                                };
                                seed_initial_pool_regions(
                                    device,
                                    &dummy_pages_region,
                                    &initialized,
                                    &InitialPoolSeedUploads {
                                        dummy_table_offset,
                                        dummy_address_bytes: &dummy_address_bytes,
                                        conv_frag_bytes: &conv_frag_bytes,
                                        identity_chunk_bytes: &identity_chunk_bytes,
                                        vocab_bytes: &vocab_bytes,
                                    },
                                )
                                .map(|()| initialized)
                            })
                        })
                    },
                )
            })
        },
    )
}

fn carve_unified_regions(
    arena: &CudaDeviceRegion,
    &UnifiedPoolPlan {
        unified_pages_plan,
        open_chunk_arena_plan,
        ple_conv_plan,
        backbone_qsa_tail_plan,
        mtp_kv_ring_keys_plan,
        mtp_kv_ring_values_plan,
        mtp_kv_ring_min_valid_positions_plan,
        slot_hyper_states_plan,
        frag_table_plan,
        ..
    }: &UnifiedPoolPlan,
    WorkspacePlan {
        moe_readout:
            WorkspaceMoeAndReadoutPlan {
                readout:
                    WorkspaceReadoutAndVerifyPlan {
                        vocabulary_token_bits,
                        ..
                    },
                ..
            },
        ..
    }: &WorkspacePlan,
) -> Result<CarvedUnifiedRegions, Qwen4CudaBackendError> {
    let mut carver = ArenaCarver::new(arena);
    let regions = CarvedUnifiedRegions {
        unified_pages_region: carver.carve(unified_pages_plan),
        gdn_open_chunk_arena: carver.carve(open_chunk_arena_plan),
        ple_conv_states: carver.carve(ple_conv_plan),
        backbone_qsa_tail_states: carver.carve(backbone_qsa_tail_plan),
        mtp_kv_ring_keys: carver.carve(mtp_kv_ring_keys_plan),
        mtp_kv_ring_values: carver.carve(mtp_kv_ring_values_plan),
        mtp_kv_ring_min_valid_positions: carver.carve(mtp_kv_ring_min_valid_positions_plan),
        slot_hyper_states: carver.carve(slot_hyper_states_plan),
        gdn_fragment_addresses: carver.carve(frag_table_plan),
        vocabulary_token_bits: carver.carve(*vocabulary_token_bits),
    };
    carver.finish().map(|()| regions)
}

fn carve_workspace_metadata(
    carver: &mut ArenaCarver<'_>,
    &WorkspaceMetadataPlan {
        token_ids,
        token_slots,
        token_positions,
        token_page_table_offsets,
        page_tables,
        sequence_slots,
        sequence_token_starts,
        prefill_sequence_token_starts,
        sequence_token_counts,
        sequence_past_lengths,
        sequence_page_table_offsets,
        conv_token_chunks,
        delta_rule_chunks,
        readout_row_indices,
        selected_readout_row_indices,
        selected_logit_union_token_ids,
        empty_seq_snap_starts,
        empty_seq_snap_counts,
        empty_snap_token_counts,
        empty_snap_fragments,
        ..
    }: &WorkspaceMetadataPlan,
) -> CarvedWorkspaceMetadata {
    let metadata = StepMetadataDeviceRegions {
        token_ids: carver.carve(token_ids),
        token_slots: carver.carve(token_slots),
        token_positions: carver.carve(token_positions),
        token_page_table_offsets: carver.carve(token_page_table_offsets),
        page_tables: carver.carve(page_tables),
        sequence_slots: carver.carve(sequence_slots),
        sequence_token_starts: carver.carve(sequence_token_starts),
        prefill_sequence_token_starts: carver.carve(prefill_sequence_token_starts),
        sequence_token_counts: carver.carve(sequence_token_counts),
        sequence_past_lengths: carver.carve(sequence_past_lengths),
        sequence_page_table_offsets: carver.carve(sequence_page_table_offsets),
        conv_token_chunks: carver.carve(conv_token_chunks),
        delta_rule_chunks: carver.carve(delta_rule_chunks),
        readout_row_indices: carver.carve(readout_row_indices),
        selected_readout_row_indices: carver.carve(selected_readout_row_indices),
        selected_logit_union_token_ids: carver.carve(selected_logit_union_token_ids),
    };
    let empty_mid_segment_saves = MidSegmentSnapshotSaves {
        sequence_snapshot_starts: carver.carve(empty_seq_snap_starts),
        sequence_snapshot_counts: carver.carve(empty_seq_snap_counts),
        snapshot_token_counts_in_segment: carver.carve(empty_snap_token_counts),
        fragment_addresses: carver.carve(empty_snap_fragments),
        snapshot_capacity: NonZeroU32::MIN,
    };
    CarvedWorkspaceMetadata {
        metadata,
        empty_mid_segment_saves,
    }
}

fn carve_verify_commit_arrays(
    block: CudaDeviceRegion,
) -> Result<CarvedVerifyCommitRegions, Qwen4CudaBackendError> {
    let stride = block.byte_count / VERIFY_COMMIT_U32_ARRAY_COUNT;
    let mut slices = [block; VERIFY_COMMIT_U32_ARRAY_COUNT];
    slices
        .iter_mut()
        .enumerate()
        .try_for_each(|(index, dst)| {
            block
                .sub_region(index.saturating_mul(stride), stride)
                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                .map(|region| *dst = region)
        })
        .map(|()| {
            let [
                accepted_counts,
                conv_accepted_counts,
                crossing_slots,
                crossing_token_starts,
                crossing_accepted_counts,
                crossing_pass0_counts,
                crossing_pass1_slots,
                crossing_pass1_starts,
                crossing_pass1_counts,
            ] = slices;
            CarvedVerifyCommitRegions {
                accepted_counts,
                conv_accepted_counts,
                crossing_slots,
                crossing_token_starts,
                crossing_accepted_counts,
                crossing_pass0_counts,
                crossing_pass1_slots,
                crossing_pass1_starts,
                crossing_pass1_counts,
            }
        })
}

fn carve_workspace(
    arena: &CudaDeviceRegion,
    WorkspacePlan {
        metadata: meta,
        attention: attn,
        moe_readout: moe,
    }: &WorkspacePlan,
) -> Result<StepWorkspaceRegions, Qwen4CudaBackendError> {
    let mut carver = ArenaCarver::new(arena);
    let CarvedWorkspaceMetadata {
        metadata,
        empty_mid_segment_saves,
    } = carve_workspace_metadata(&mut carver, meta);
    let verify_commit_u32_block = carver.carve(moe.readout.verify_commit_u32_block);
    let mut workspace = build_carved_workspace(
        &mut carver,
        metadata,
        empty_mid_segment_saves,
        attn,
        moe,
        verify_commit_u32_block,
    );
    finalize_carved_workspace(carver, &mut workspace, verify_commit_u32_block).map(|()| workspace)
}

fn build_carved_workspace(
    carver: &mut ArenaCarver<'_>,
    metadata: StepMetadataDeviceRegions,
    empty_mid_segment_saves: MidSegmentSnapshotSaves,
    &WorkspaceAttentionPlan {
        embedded_rows,
        hyper_states,
        hyper_normed,
        hc_silu,
        hc_silu_split_k_partials,
        block_input,
        block_output,
        ple_fp8_staging,
        ple_embeddings,
        ple_keys,
        ple_values,
        ple_keys_normed,
        ple_queries_normed,
        ple_gated_values,
        ple_conv_input,
        gdn_qkv,
        gdn_z,
        gdn_a,
        gdn_b,
        gdn_convolved,
        gdn_token_gates,
        gdn_norm_q,
        gdn_norm_k,
        gdn_residual_weights,
        gdn_query_coefficients,
        gdn_decays_to_chunk_end,
        gdn_decays_since_chunk_start,
        gdn_heads_out,
        gdn_gated_out,
        qsa_q_gate,
        qsa_k,
        qsa_v,
        qsa_prepared_q,
        qsa_gate,
        qsa_index_qk,
        qsa_index_q,
        qsa_selected_counts,
        qsa_selected_indices,
        qsa_split_k_scratch,
        qsa_attn_out,
    }: &WorkspaceAttentionPlan,
    &WorkspaceMoeAndReadoutPlan {
        moe_router_logits,
        moe_token_experts,
        moe_routing_weights,
        moe_shared_gate_scales,
        moe_grouped_row_token_indices,
        moe_assignment_grouped_row_indices,
        moe_block_histograms,
        moe_tile_experts,
        moe_tile_first_rows,
        moe_tile_row_counts,
        moe_tile_count,
        moe_quantized_input_packed,
        moe_quantized_input_scales,
        moe_routed_gate_up,
        moe_routed_swiglu_bf16,
        moe_routed_swiglu_packed,
        moe_routed_swiglu_scales,
        moe_routed_down,
        moe_routed_combined,
        moe_shared_gate,
        moe_shared_up,
        moe_shared_swiglu,
        moe_shared_out,
        readout:
            WorkspaceReadoutAndVerifyPlan {
                readout_hidden,
                logits_f32,
                selected_lm_head_weight,
                selected_logits_f32,
                highest_logits,
                sampling_row_allowed_bitmasks,
                sampling_row_disallowed_token_ids,
                sampling_row_configs,
                sampling_pass1_partials,
                sampled_logit_records,
                verify_gdn_conv_inputs,
                verify_gdn_a,
                verify_gdn_b,
                verify_qsa_index_qk,
                verify_layer_conv_fragments,
                verify_identity_segment_chunks,
                mtp_chain_single_use_token_ids,
                mtp_chain_sampled_records,
                dfloat11_staging,
                ..
            },
    }: &WorkspaceMoeAndReadoutPlan,
    verify_commit_u32_block: CudaDeviceRegion,
) -> StepWorkspaceRegions {
    StepWorkspaceRegions {
        metadata,
        empty_mid_segment_saves,
        embedded_rows: carver.carve(embedded_rows),
        hyper_states: carver.carve(hyper_states),
        hyper_normed: carver.carve(hyper_normed),
        hc_silu: carver.carve(hc_silu),
        hc_silu_split_k_partials: carver.carve(hc_silu_split_k_partials),
        block_input: carver.carve(block_input),
        block_output: carver.carve(block_output),
        ple_fp8_staging: carver.carve(ple_fp8_staging),
        ple_embeddings: carver.carve(ple_embeddings),
        ple_keys: carver.carve(ple_keys),
        ple_values: carver.carve(ple_values),
        ple_keys_normed: carver.carve(ple_keys_normed),
        ple_queries_normed: carver.carve(ple_queries_normed),
        ple_gated_values: carver.carve(ple_gated_values),
        ple_conv_input: carver.carve(ple_conv_input),
        gdn_qkv: carver.carve(gdn_qkv),
        gdn_z: carver.carve(gdn_z),
        gdn_a: carver.carve(gdn_a),
        gdn_b: carver.carve(gdn_b),
        gdn_convolved: carver.carve(gdn_convolved),
        gdn_token_gates: carver.carve(gdn_token_gates),
        gdn_norm_q: carver.carve(gdn_norm_q),
        gdn_norm_k: carver.carve(gdn_norm_k),
        gdn_residual_weights: carver.carve(gdn_residual_weights),
        gdn_query_coefficients: carver.carve(gdn_query_coefficients),
        gdn_decays_to_chunk_end: carver.carve(gdn_decays_to_chunk_end),
        gdn_decays_since_chunk_start: carver.carve(gdn_decays_since_chunk_start),
        gdn_heads_out: carver.carve(gdn_heads_out),
        gdn_gated_out: carver.carve(gdn_gated_out),
        qsa_q_gate: carver.carve(qsa_q_gate),
        qsa_k: carver.carve(qsa_k),
        qsa_v: carver.carve(qsa_v),
        qsa_prepared_q: carver.carve(qsa_prepared_q),
        qsa_gate: carver.carve(qsa_gate),
        qsa_index_qk: carver.carve(qsa_index_qk),
        qsa_index_q: carver.carve(qsa_index_q),
        qsa_selected_counts: carver.carve(qsa_selected_counts),
        qsa_selected_indices: carver.carve(qsa_selected_indices),
        qsa_split_k_scratch: carver.carve(qsa_split_k_scratch),
        qsa_attn_out: carver.carve(qsa_attn_out),
        moe_router_logits: carver.carve(moe_router_logits),
        moe_token_experts: carver.carve(moe_token_experts),
        moe_routing_weights: carver.carve(moe_routing_weights),
        moe_shared_gate_scales: carver.carve(moe_shared_gate_scales),
        moe_grouped_row_token_indices: carver.carve(moe_grouped_row_token_indices),
        moe_assignment_grouped_row_indices: carver.carve(moe_assignment_grouped_row_indices),
        moe_block_histograms: carver.carve(moe_block_histograms),
        moe_tile_experts: carver.carve(moe_tile_experts),
        moe_tile_first_rows: carver.carve(moe_tile_first_rows),
        moe_tile_row_counts: carver.carve(moe_tile_row_counts),
        moe_tile_count: carver.carve(moe_tile_count),
        moe_quantized_input_packed: carver.carve(moe_quantized_input_packed),
        moe_quantized_input_scales: carver.carve(moe_quantized_input_scales),
        moe_routed_gate_up: carver.carve(moe_routed_gate_up),
        moe_routed_swiglu_bf16: carver.carve(moe_routed_swiglu_bf16),
        moe_routed_swiglu_packed: carver.carve(moe_routed_swiglu_packed),
        moe_routed_swiglu_scales: carver.carve(moe_routed_swiglu_scales),
        moe_routed_down: carver.carve(moe_routed_down),
        moe_routed_combined: carver.carve(moe_routed_combined),
        moe_shared_gate: carver.carve(moe_shared_gate),
        moe_shared_up: carver.carve(moe_shared_up),
        moe_shared_swiglu: carver.carve(moe_shared_swiglu),
        moe_shared_out: carver.carve(moe_shared_out),
        readout_hidden: carver.carve(readout_hidden),
        logits_f32: carver.carve(logits_f32),
        selected_lm_head_weight: carver.carve(selected_lm_head_weight),
        selected_logits_f32: carver.carve(selected_logits_f32),
        highest_logits: carver.carve(highest_logits),
        sampling_row_allowed_bitmasks: carver.carve(sampling_row_allowed_bitmasks),
        sampling_row_disallowed_token_ids: carver.carve(sampling_row_disallowed_token_ids),
        sampling_row_configs: carver.carve(sampling_row_configs),
        sampling_pass1_partials: carver.carve(sampling_pass1_partials),
        sampled_logit_records: carver.carve(sampled_logit_records),
        verify_gdn_conv_inputs: carver.carve(verify_gdn_conv_inputs),
        verify_gdn_a: carver.carve(verify_gdn_a),
        verify_gdn_b: carver.carve(verify_gdn_b),
        verify_qsa_index_qk: carver.carve(verify_qsa_index_qk),
        verify_layer_conv_fragments: carver.carve(verify_layer_conv_fragments),
        verify_commit_u32_block,
        verify_accepted_counts: verify_commit_u32_block,
        verify_conv_accepted_counts: verify_commit_u32_block,
        verify_crossing_slots: verify_commit_u32_block,
        verify_crossing_token_starts: verify_commit_u32_block,
        verify_crossing_accepted_counts: verify_commit_u32_block,
        verify_crossing_pass0_counts: verify_commit_u32_block,
        verify_crossing_pass1_slots: verify_commit_u32_block,
        verify_crossing_pass1_starts: verify_commit_u32_block,
        verify_crossing_pass1_counts: verify_commit_u32_block,
        verify_identity_segment_chunks: carver.carve(verify_identity_segment_chunks),
        mtp_chain_single_use_token_ids: carver.carve(mtp_chain_single_use_token_ids),
        mtp_chain_sampled_records: carver.carve(mtp_chain_sampled_records),
        dfloat11_staging: carver.carve(dfloat11_staging),
    }
}

fn finalize_carved_workspace(
    carver: ArenaCarver<'_>,
    workspace: &mut StepWorkspaceRegions,
    verify_commit_u32_block: CudaDeviceRegion,
) -> Result<(), Qwen4CudaBackendError> {
    carver
        .finish()
        .and_then(|()| carve_verify_commit_arrays(verify_commit_u32_block))
        .map(|commit| apply_verify_commit_regions(workspace, &commit))
}

const fn apply_verify_commit_regions(
    StepWorkspaceRegions {
        verify_accepted_counts,
        verify_conv_accepted_counts,
        verify_crossing_slots,
        verify_crossing_token_starts,
        verify_crossing_accepted_counts,
        verify_crossing_pass0_counts,
        verify_crossing_pass1_slots,
        verify_crossing_pass1_starts,
        verify_crossing_pass1_counts,
        ..
    }: &mut StepWorkspaceRegions,
    &CarvedVerifyCommitRegions {
        accepted_counts,
        conv_accepted_counts,
        crossing_slots,
        crossing_token_starts,
        crossing_accepted_counts,
        crossing_pass0_counts,
        crossing_pass1_slots,
        crossing_pass1_starts,
        crossing_pass1_counts,
    }: &CarvedVerifyCommitRegions,
) {
    *verify_accepted_counts = accepted_counts;
    *verify_conv_accepted_counts = conv_accepted_counts;
    *verify_crossing_slots = crossing_slots;
    *verify_crossing_token_starts = crossing_token_starts;
    *verify_crossing_accepted_counts = crossing_accepted_counts;
    *verify_crossing_pass0_counts = crossing_pass0_counts;
    *verify_crossing_pass1_slots = crossing_pass1_slots;
    *verify_crossing_pass1_starts = crossing_pass1_starts;
    *verify_crossing_pass1_counts = crossing_pass1_counts;
}

struct SlotFragmentAddressLayout<'layout> {
    unified_base_pointer: u64,
    page_stride_bytes: usize,
    open_chunk_arena_base_pointer: u64,
    open_chunk_slot_bytes: usize,
    fragment_locations: &'layout [UnifiedFragmentLocation],
    open_chunk_fragment_offsets: &'layout [usize],
}

struct CarvedUnifiedRegions {
    unified_pages_region: CudaDeviceRegion,
    gdn_open_chunk_arena: CudaDeviceRegion,
    ple_conv_states: CudaDeviceRegion,
    backbone_qsa_tail_states: CudaDeviceRegion,
    mtp_kv_ring_keys: CudaDeviceRegion,
    mtp_kv_ring_values: CudaDeviceRegion,
    mtp_kv_ring_min_valid_positions: CudaDeviceRegion,
    slot_hyper_states: CudaDeviceRegion,
    gdn_fragment_addresses: CudaDeviceRegion,
    vocabulary_token_bits: CudaDeviceRegion,
}

struct InitialPoolSeedUploads<'seed> {
    dummy_table_offset: usize,
    dummy_address_bytes: &'seed [u8],
    conv_frag_bytes: &'seed [u8],
    identity_chunk_bytes: &'seed [u8],
    vocab_bytes: &'seed [u8],
}

struct SeededDeviceUpload<'upload> {
    region: &'upload CudaDeviceRegion,
    offset: usize,
    bytes: &'upload [u8],
}

struct CarvedVerifyCommitRegions {
    accepted_counts: CudaDeviceRegion,
    conv_accepted_counts: CudaDeviceRegion,
    crossing_slots: CudaDeviceRegion,
    crossing_token_starts: CudaDeviceRegion,
    crossing_accepted_counts: CudaDeviceRegion,
    crossing_pass0_counts: CudaDeviceRegion,
    crossing_pass1_slots: CudaDeviceRegion,
    crossing_pass1_starts: CudaDeviceRegion,
    crossing_pass1_counts: CudaDeviceRegion,
}

struct CarvedWorkspaceMetadata {
    metadata: StepMetadataDeviceRegions,
    empty_mid_segment_saves: MidSegmentSnapshotSaves,
}

struct InitializedPinnedAllocation<TValue> {
    allocation: CudaPinnedHostAllocation,
    value: TValue,
}

struct PinnedAndDeviceByteCounts {
    fixed_device_overhead: usize,
    pinned_upload_slot: usize,
    pinned_verify_commit_offset: usize,
    pinned_readout_offset: usize,
    pinned_selected_readout_offset: usize,
    pinned_total: NonZeroUsize,
}

struct UnifiedPoolPlan {
    unified_pages_plan: ArenaSlicePlan,
    open_chunk_arena_plan: ArenaSlicePlan,
    ple_conv_plan: ArenaSlicePlan,
    backbone_qsa_tail_plan: ArenaSlicePlan,
    qsa_tail_layer_count: usize,
    qsa_tail_layer_bytes: usize,
    mtp_kv_ring_capacity: NonZeroU32,
    mtp_kv_effective_window: NonZeroU32,
    mtp_kv_ring_keys_plan: ArenaSlicePlan,
    mtp_kv_ring_values_plan: ArenaSlicePlan,
    mtp_kv_ring_min_valid_positions_plan: ArenaSlicePlan,
    slot_hyper_states_plan: ArenaSlicePlan,
    frag_table_plan: ArenaSlicePlan,
}

struct InitializedPools {
    unified_pages_region: CudaDeviceRegion,
    gdn_open_chunk_arena: CudaDeviceRegion,
    kv_layers: Vec<QsaLayerKvPages>,
    gdn_fragment_addresses: CudaDeviceRegion,
    ple_conv_states: CudaDeviceRegion,
    backbone_qsa_tail_states: CudaDeviceRegion,
    qsa_tail_states: Vec<CudaDeviceRegion>,
    mtp_kv_ring_keys: CudaDeviceRegion,
    mtp_kv_ring_values: CudaDeviceRegion,
    mtp_kv_ring_min_valid_positions: CudaDeviceRegion,
    slot_hyper_states: CudaDeviceRegion,
    vocabulary_token_bits: CudaDeviceRegion,
    workspace: StepWorkspaceRegions,
}

struct WorkspaceMetadataPlan {
    metadata_bytes: usize,
    token_ids: ArenaSlicePlan,
    token_slots: ArenaSlicePlan,
    token_positions: ArenaSlicePlan,
    token_page_table_offsets: ArenaSlicePlan,
    page_tables: ArenaSlicePlan,
    sequence_slots: ArenaSlicePlan,
    sequence_token_starts: ArenaSlicePlan,
    prefill_sequence_token_starts: ArenaSlicePlan,
    sequence_token_counts: ArenaSlicePlan,
    sequence_past_lengths: ArenaSlicePlan,
    sequence_page_table_offsets: ArenaSlicePlan,
    conv_token_chunks: ArenaSlicePlan,
    delta_rule_chunks: ArenaSlicePlan,
    readout_row_indices: ArenaSlicePlan,
    selected_readout_row_indices: ArenaSlicePlan,
    selected_logit_union_token_ids: ArenaSlicePlan,
    empty_seq_snap_starts: ArenaSlicePlan,
    empty_seq_snap_counts: ArenaSlicePlan,
    empty_snap_token_counts: ArenaSlicePlan,
    empty_snap_fragments: ArenaSlicePlan,
}

struct WorkspaceAttentionPlan {
    embedded_rows: ArenaSlicePlan,
    hyper_states: ArenaSlicePlan,
    hyper_normed: ArenaSlicePlan,
    hc_silu: ArenaSlicePlan,
    hc_silu_split_k_partials: ArenaSlicePlan,
    block_input: ArenaSlicePlan,
    block_output: ArenaSlicePlan,
    ple_fp8_staging: ArenaSlicePlan,
    ple_embeddings: ArenaSlicePlan,
    ple_keys: ArenaSlicePlan,
    ple_values: ArenaSlicePlan,
    ple_keys_normed: ArenaSlicePlan,
    ple_queries_normed: ArenaSlicePlan,
    ple_gated_values: ArenaSlicePlan,
    ple_conv_input: ArenaSlicePlan,
    gdn_qkv: ArenaSlicePlan,
    gdn_z: ArenaSlicePlan,
    gdn_a: ArenaSlicePlan,
    gdn_b: ArenaSlicePlan,
    gdn_convolved: ArenaSlicePlan,
    gdn_token_gates: ArenaSlicePlan,
    gdn_norm_q: ArenaSlicePlan,
    gdn_norm_k: ArenaSlicePlan,
    gdn_residual_weights: ArenaSlicePlan,
    gdn_query_coefficients: ArenaSlicePlan,
    gdn_decays_to_chunk_end: ArenaSlicePlan,
    gdn_decays_since_chunk_start: ArenaSlicePlan,
    gdn_heads_out: ArenaSlicePlan,
    gdn_gated_out: ArenaSlicePlan,
    qsa_q_gate: ArenaSlicePlan,
    qsa_k: ArenaSlicePlan,
    qsa_v: ArenaSlicePlan,
    qsa_prepared_q: ArenaSlicePlan,
    qsa_gate: ArenaSlicePlan,
    qsa_index_qk: ArenaSlicePlan,
    qsa_index_q: ArenaSlicePlan,
    qsa_selected_counts: ArenaSlicePlan,
    qsa_selected_indices: ArenaSlicePlan,
    qsa_split_k_scratch: ArenaSlicePlan,
    qsa_attn_out: ArenaSlicePlan,
}

struct WorkspaceReadoutAndVerifyPlan {
    verify_token_capacity: NonZeroU32,
    readout_hidden: ArenaSlicePlan,
    logits_f32: ArenaSlicePlan,
    selected_lm_head_weight: ArenaSlicePlan,
    selected_logits_f32: ArenaSlicePlan,
    highest_logits: ArenaSlicePlan,
    sampling_row_allowed_bitmasks: ArenaSlicePlan,
    sampling_row_disallowed_token_ids: ArenaSlicePlan,
    sampling_row_configs: ArenaSlicePlan,
    sampling_pass1_partials: ArenaSlicePlan,
    sampled_logit_records: ArenaSlicePlan,
    verify_gdn_conv_inputs: ArenaSlicePlan,
    verify_gdn_a: ArenaSlicePlan,
    verify_gdn_b: ArenaSlicePlan,
    verify_qsa_index_qk: ArenaSlicePlan,
    verify_layer_conv_fragments: ArenaSlicePlan,
    verify_commit_u32_block: ArenaSlicePlan,
    verify_identity_segment_chunks: ArenaSlicePlan,
    mtp_chain_single_use_token_ids: ArenaSlicePlan,
    mtp_chain_sampled_records: ArenaSlicePlan,
    dfloat11_staging: ArenaSlicePlan,
    vocabulary_token_bits: ArenaSlicePlan,
}

struct WorkspaceMoeAndReadoutPlan {
    moe_router_logits: ArenaSlicePlan,
    moe_token_experts: ArenaSlicePlan,
    moe_routing_weights: ArenaSlicePlan,
    moe_shared_gate_scales: ArenaSlicePlan,
    moe_grouped_row_token_indices: ArenaSlicePlan,
    moe_assignment_grouped_row_indices: ArenaSlicePlan,
    moe_block_histograms: ArenaSlicePlan,
    moe_tile_experts: ArenaSlicePlan,
    moe_tile_first_rows: ArenaSlicePlan,
    moe_tile_row_counts: ArenaSlicePlan,
    moe_tile_count: ArenaSlicePlan,
    moe_quantized_input_packed: ArenaSlicePlan,
    moe_quantized_input_scales: ArenaSlicePlan,
    moe_routed_gate_up: ArenaSlicePlan,
    moe_routed_swiglu_bf16: ArenaSlicePlan,
    moe_routed_swiglu_packed: ArenaSlicePlan,
    moe_routed_swiglu_scales: ArenaSlicePlan,
    moe_routed_down: ArenaSlicePlan,
    moe_routed_combined: ArenaSlicePlan,
    moe_shared_gate: ArenaSlicePlan,
    moe_shared_up: ArenaSlicePlan,
    moe_shared_swiglu: ArenaSlicePlan,
    moe_shared_out: ArenaSlicePlan,
    readout: WorkspaceReadoutAndVerifyPlan,
}

struct WorkspacePlan {
    metadata: WorkspaceMetadataPlan,
    attention: WorkspaceAttentionPlan,
    moe_readout: WorkspaceMoeAndReadoutPlan,
}

struct PoolSlotCounts {
    total_unified_pages: NonZeroU32,
    active_slots: NonZeroU32,
}

struct AllPoolsPlan {
    total_device_bytes: usize,
    fixed_device_overhead_bytes: usize,
    total_unified_pages: NonZeroU32,
    total_active_slots: NonZeroU32,
    pinned_upload_slot_bytes: usize,
    pinned_verify_commit_offset_bytes: usize,
    pinned_readout_offset_bytes: usize,
    pinned_selected_readout_offset_bytes: usize,
    pinned_total_bytes: NonZeroUsize,
    layout: UnifiedPageLayout,
    unified: UnifiedPoolPlan,
    workspace: WorkspacePlan,
}

struct MetadataUploadSlice<'slice> {
    words: &'slice [u32],
    region: CudaDeviceRegion,
}

struct MaskedRowBitmask<'slice> {
    row_index: usize,
    bit_words: &'slice [u32],
}

struct SamplingUploadArrays<'slice> {
    configs: Vec<RowSamplingConfig>,
    disallowed_words: Vec<u32>,
    masked_rows: Vec<MaskedRowBitmask<'slice>>,
}

struct StagedRowBitmaskCopy {
    host_offset: usize,
    row_index: usize,
}

struct StagedSamplingUpload {
    mask_copies: Vec<StagedRowBitmaskCopy>,
    next_cursor: usize,
}

/// Unified dynamic KV and recurrent-state device arena, pre-sized step workspace, and
/// ring-buffered pinned host staging for round metadata, verify commits, GPU sampling, and readouts.
#[derive(Debug)]
pub struct Qwen4DevicePools {
    device_allocation: CudaDeviceAllocation,
    fixed_device_overhead_bytes: usize,
    pub pinned_host_staging: CudaPinnedHostAllocation,
    pub unified_pages_region: CudaDeviceRegion,
    pub gdn_open_chunk_arena: CudaDeviceRegion,
    pub open_chunk_slot_bytes: usize,
    pub open_chunk_fragment_offsets: Vec<usize>,
    pub kv_layers: Vec<QsaLayerKvPages>,
    pub total_kv_pages: NonZeroU32,
    pub dummy_kv_page: u32,
    pub total_active_slots: NonZeroU32,
    pub dummy_active_slot: u32,
    pub verify_token_capacity: NonZeroU32,
    pub page_stride_bytes: usize,
    pub bytes_per_kv_page: NonZeroU64,
    pub page_stride_bf16_elements: NonZeroU32,
    pub persistent_page_count: usize,
    pub kv_pages_per_recurrent_state: NonZeroU32,
    pub gdn_fragment_addresses: CudaDeviceRegion,
    pub gdn_fragments_per_slot: NonZeroU32,
    pub gdn_fragment_locations: Vec<UnifiedFragmentLocation>,
    pub gdn_layer_fragments: Vec<GdnLayerFragmentOffsets>,
    pub ple_conv_states: CudaDeviceRegion,
    pub ple_slot_bytes: usize,
    pub ple_snapshot_slices: Vec<PageByteSlice>,
    pub backbone_qsa_tail_states: CudaDeviceRegion,
    pub qsa_tail_states: Vec<CudaDeviceRegion>,
    pub qsa_tail_slot_bytes: usize,
    pub qsa_tail_snapshot_slices: Vec<Vec<PageByteSlice>>,
    pub mtp_kv_ring_capacity: NonZeroU32,
    pub mtp_kv_effective_window: NonZeroU32,
    pub mtp_kv_ring_keys: CudaDeviceRegion,
    pub mtp_kv_ring_values: CudaDeviceRegion,
    pub mtp_kv_ring_min_valid_positions: CudaDeviceRegion,
    pub slot_hyper_states: CudaDeviceRegion,
    pub hyper_state_row_bytes: usize,
    pub last_hyper_state_snapshot_slices: Vec<PageByteSlice>,
    pub vocabulary_token_bits: CudaDeviceRegion,
    pub vocabulary_bitmask_words: usize,
    pub workspace: StepWorkspaceRegions,
    pub pinned_upload_slot_bytes: usize,
    pub pinned_verify_commit_offset_bytes: usize,
    pub pinned_readout_offset_bytes: usize,
    pub pinned_selected_readout_offset_bytes: usize,
    active_upload_slot: usize,
}

impl Qwen4DevicePools {
    pub fn allocate(
        device: &CudaDevice,
        dimensions: &Qwen4ModelDimensions,
        capacity: &Qwen4BackendCapacity,
        precision: Qwen4CheckpointPrecision,
        vocabulary_token_ids: &AllowedTokenIdSet,
    ) -> Result<Self, Qwen4CudaBackendError> {
        let vocabulary_bitmask_words =
            dimensions.vocabulary_size.get().div_ceil(u32::BITS).max(1) as usize;
        let plan = plan_all_pools(dimensions, capacity, precision)?;
        let dummy_kv_page = capacity.kv_page_count.get();
        let dummy_active_slot = capacity.recurrent_state_slot_count.get();
        let first_dummy_recurrent = dummy_kv_page.saturating_add(1);
        let dummy_recurrent_pages: Vec<u32> = (0..plan.layout.kv_pages_per_recurrent_state.get())
            .map(|offset| first_dummy_recurrent.saturating_add(offset))
            .collect();

        CudaPinnedHostAllocation::new(device, plan.pinned_total_bytes)
            .map_err(Qwen4CudaBackendError::CudaDriver)
            .and_then(|pinned_host_staging| {
                initialize_or_free_pinned_allocation(device, pinned_host_staging, || {
                    device
                        .allocate_memory(plan.total_device_bytes)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                        .and_then(|device_allocation| {
                            InitializedDeviceAllocation::initialize_or_free(
                                device,
                                device_allocation,
                                |region| {
                                    initialize_pools(
                                        device,
                                        region,
                                        &plan,
                                        dummy_active_slot,
                                        &dummy_recurrent_pages,
                                        vocabulary_token_ids,
                                        dimensions.vocabulary_size.get(),
                                    )
                                },
                            )
                        })
                })
            })
            .map(|initialized| {
                Self::from_initialized(
                    plan,
                    initialized,
                    dummy_kv_page,
                    dummy_active_slot,
                    vocabulary_bitmask_words,
                )
            })
    }

    fn from_initialized(
        AllPoolsPlan {
            layout,
            unified,
            workspace: workspace_plan,
            total_unified_pages,
            total_active_slots,
            fixed_device_overhead_bytes,
            pinned_upload_slot_bytes,
            pinned_verify_commit_offset_bytes,
            pinned_readout_offset_bytes,
            pinned_selected_readout_offset_bytes,
            ..
        }: AllPoolsPlan,
        InitializedPinnedAllocation {
            allocation: pinned_host_staging,
            value:
                InitializedDeviceAllocation {
                    allocation: device_allocation,
                    value:
                        InitializedPools {
                            unified_pages_region,
                            gdn_open_chunk_arena,
                            kv_layers,
                            gdn_fragment_addresses,
                            ple_conv_states,
                            backbone_qsa_tail_states,
                            qsa_tail_states,
                            mtp_kv_ring_keys,
                            mtp_kv_ring_values,
                            mtp_kv_ring_min_valid_positions,
                            slot_hyper_states,
                            vocabulary_token_bits,
                            workspace,
                        },
                },
        }: InitializedPinnedAllocation<InitializedDeviceAllocation<InitializedPools>>,
        dummy_kv_page: u32,
        dummy_active_slot: u32,
        vocabulary_bitmask_words: usize,
    ) -> Self {
        Self {
            device_allocation,
            fixed_device_overhead_bytes,
            pinned_host_staging,
            unified_pages_region,
            gdn_open_chunk_arena,
            open_chunk_slot_bytes: layout.open_chunk_slot_bytes,
            open_chunk_fragment_offsets: layout.open_chunk_fragment_offsets,
            kv_layers,
            total_kv_pages: total_unified_pages,
            dummy_kv_page,
            total_active_slots,
            dummy_active_slot,
            verify_token_capacity: workspace_plan.moe_readout.readout.verify_token_capacity,
            page_stride_bytes: layout.page_stride_bytes,
            bytes_per_kv_page: layout.bytes_per_kv_page,
            page_stride_bf16_elements: layout.page_stride_bf16_elements,
            persistent_page_count: layout.persistent_page_count,
            kv_pages_per_recurrent_state: layout.kv_pages_per_recurrent_state,
            gdn_fragment_addresses,
            gdn_fragments_per_slot: layout.fragments_per_slot,
            gdn_fragment_locations: layout.fragment_locations,
            gdn_layer_fragments: layout.layer_fragments,
            ple_conv_states,
            ple_slot_bytes: layout.ple_slot_bytes,
            ple_snapshot_slices: layout.ple_snapshot_slices,
            backbone_qsa_tail_states,
            qsa_tail_states,
            qsa_tail_slot_bytes: layout.qsa_tail_slot_bytes,
            qsa_tail_snapshot_slices: layout.qsa_tail_snapshot_slices,
            mtp_kv_ring_capacity: unified.mtp_kv_ring_capacity,
            mtp_kv_effective_window: unified.mtp_kv_effective_window,
            mtp_kv_ring_keys,
            mtp_kv_ring_values,
            mtp_kv_ring_min_valid_positions,
            slot_hyper_states,
            hyper_state_row_bytes: layout.hyper_state_row_bytes,
            last_hyper_state_snapshot_slices: layout.last_hyper_state_snapshot_slices,
            vocabulary_token_bits,
            vocabulary_bitmask_words,
            workspace,
            pinned_upload_slot_bytes,
            pinned_verify_commit_offset_bytes,
            pinned_readout_offset_bytes,
            pinned_selected_readout_offset_bytes,
            active_upload_slot: 0,
        }
    }

    pub const fn fixed_device_overhead_bytes(&self) -> u64 {
        self.fixed_device_overhead_bytes as u64
    }

    pub fn free(self, device: &CudaDevice) -> Result<(), Qwen4CudaBackendError> {
        [
            self.pinned_host_staging.free(device),
            device.free_memory(self.device_allocation),
        ]
        .into_iter()
        .fold(Ok(()), Result::and)
        .map_err(Qwen4CudaBackendError::CudaDriver)
    }

    pub const fn max_verify_tokens_per_slot() -> u32 {
        MAX_VERIFY_TOKENS_PER_SLOT
    }

    pub const fn pinned_host_bytes(&self) -> u64 {
        self.pinned_host_staging.byte_count() as u64
    }

    pub fn qwen4_35b_a3b_fixed_overhead_and_page_bytes(
        active_slots: NonZeroU32,
        weight_compression: WeightCompression,
    ) -> Result<UnifiedPoolSizing, Qwen4CudaBackendError> {
        let dims = Qwen4ModelDimensions::qwen4_35b_a3b();
        let max_context_pages =
            NonZeroU32::new(u32::try_from(MAX_CONTEXT_TOKENS / 64).unwrap_or(4_096))
                .unwrap_or(NonZeroU32::MIN);
        let probe_capacity = Qwen4BackendCapacity::for_qwen4_35b_a3b(
            active_slots,
            NonZeroU32::MIN,
            max_context_pages,
            EmbeddingPlacement::Device,
            weight_compression,
        );
        plan_all_pools(&dims, &probe_capacity, Qwen4CheckpointPrecision::Nvfp4Mixed).map(
            |AllPoolsPlan {
                 fixed_device_overhead_bytes,
                 layout,
                 ..
             }| UnifiedPoolSizing {
                fixed_overhead_bytes: fixed_device_overhead_bytes as u64,
                page_stride_bytes: layout.bytes_per_kv_page.get(),
                pages_per_recurrent_state: layout.kv_pages_per_recurrent_state.get(),
            },
        )
    }

    pub const fn selected_logit_column_alignment() -> u32 {
        SELECTED_LOGIT_COLUMN_ALIGNMENT
    }

    pub const fn selected_logit_column_capacity(vocabulary_size: NonZeroU32) -> u32 {
        selected_logit_column_capacity(vocabulary_size)
    }

    pub fn unified_page_region(
        &self,
        page_id: u32,
    ) -> Result<CudaDeviceRegion, Qwen4CudaBackendError> {
        (page_id as usize)
            .checked_mul(self.page_stride_bytes)
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|byte_offset| {
                self.unified_pages_region
                    .sub_region(byte_offset, self.page_stride_bytes)
                    .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
            })
    }

    /// Copies per-sequence single-use token IDs into the next ring-buffered pinned host slot and
    /// enqueues an async H2D copy into `workspace.mtp_chain_single_use_token_ids`.
    pub fn upload_mtp_chain_single_use_token_ids_async(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        token_ids: &[u32],
    ) -> Result<(), Qwen4CudaBackendError> {
        let slot_base = self
            .active_upload_slot
            .saturating_mul(self.pinned_upload_slot_bytes);
        self.active_upload_slot =
            self.active_upload_slot.saturating_add(1) % METADATA_UPLOAD_RING_SLOTS;
        token_ids
            .len()
            .checked_mul(size_of::<u32>())
            .and_then(|byte_len| {
                slot_base
                    .checked_add(byte_len)
                    .map(|slot_end| (byte_len, slot_end))
            })
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|(byte_len, slot_end)| {
                self.pinned_host_staging
                    .as_mut_slice()
                    .get_mut(slot_base..slot_end)
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .map(|destination| {
                        for (chunk, &word) in
                            destination.as_chunks_mut::<4>().0.iter_mut().zip(token_ids)
                        {
                            *chunk = word.to_le_bytes();
                        }
                        byte_len
                    })
            })
            .and_then(|byte_len| {
                stream
                    .copy_pinned_host_to_device_async(
                        device,
                        &self.pinned_host_staging,
                        slot_base,
                        &self.workspace.mtp_chain_single_use_token_ids,
                        0,
                        byte_len,
                    )
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
    }

    /// Copies per-slot MTP KV ring start positions into the next ring-buffered pinned host slot
    /// and enqueues an async H2D copy into `mtp_kv_ring_min_valid_positions`.
    pub fn upload_mtp_kv_ring_min_valid_positions_async(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        start_positions: &[u32],
    ) -> Result<(), Qwen4CudaBackendError> {
        let slot_base = self
            .active_upload_slot
            .saturating_mul(self.pinned_upload_slot_bytes);
        self.active_upload_slot =
            self.active_upload_slot.saturating_add(1) % METADATA_UPLOAD_RING_SLOTS;
        start_positions
            .len()
            .checked_mul(size_of::<u32>())
            .and_then(|byte_len| {
                slot_base
                    .checked_add(byte_len)
                    .map(|slot_end| (byte_len, slot_end))
            })
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|(byte_len, slot_end)| {
                self.pinned_host_staging
                    .as_mut_slice()
                    .get_mut(slot_base..slot_end)
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .map(|destination| {
                        for (chunk, &word) in destination
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(start_positions)
                        {
                            *chunk = word.to_le_bytes();
                        }
                        byte_len
                    })
            })
            .and_then(|byte_len| {
                stream
                    .copy_pinned_host_to_device_async(
                        device,
                        &self.pinned_host_staging,
                        slot_base,
                        &self.mtp_kv_ring_min_valid_positions,
                        0,
                        byte_len,
                    )
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
    }

    /// Copies per-round metadata and optional GPU sampling inputs into the active ring-buffered
    /// pinned host slot and queues asynchronous H2D copies on `stream`.
    pub fn upload_round_metadata_async(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        round: &PreparedRound,
    ) -> Result<(), Qwen4CudaBackendError> {
        let slot_base = self
            .active_upload_slot
            .saturating_mul(self.pinned_upload_slot_bytes);
        self.active_upload_slot =
            self.active_upload_slot.saturating_add(1) % METADATA_UPLOAD_RING_SLOTS;
        let slot_end = slot_base.saturating_add(self.pinned_upload_slot_bytes);

        let uploads = Self::metadata_upload_slices(self.workspace.metadata, round);
        let mut host_offsets = [0_usize; METADATA_UPLOAD_SLICE_COUNT];
        let mut host_lengths = [0_usize; METADATA_UPLOAD_SLICE_COUNT];
        let mut cursor = 0_usize;

        self.pinned_host_staging
            .as_mut_slice()
            .get_mut(slot_base..slot_end)
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|host_slice| {
                uploads
                    .iter()
                    .zip(host_offsets.iter_mut().zip(host_lengths.iter_mut()))
                    .try_for_each(
                        |(&MetadataUploadSlice { words, .. }, (offset_slot, length_slot))| {
                            words
                                .len()
                                .checked_mul(size_of::<u32>())
                                .and_then(|byte_len| {
                                    cursor.checked_add(byte_len).map(|end| (byte_len, end))
                                })
                                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                .and_then(|(byte_len, end)| {
                                    host_slice
                                        .get_mut(cursor..end)
                                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                        .map(|destination| {
                                            for (chunk, &word) in destination
                                                .as_chunks_mut::<4>()
                                                .0
                                                .iter_mut()
                                                .zip(words)
                                            {
                                                *chunk = word.to_le_bytes();
                                            }
                                            *offset_slot = slot_base.saturating_add(cursor);
                                            *length_slot = byte_len;
                                            cursor = end;
                                        })
                                })
                        },
                    )
            })
            .and_then(|()| {
                uploads
                    .iter()
                    .zip(host_offsets.iter().zip(host_lengths.iter()))
                    .try_for_each(
                        |(&MetadataUploadSlice { region, .. }, (&host_offset, &byte_len))| {
                            if byte_len == 0 {
                                Ok(())
                            } else {
                                stream
                                    .copy_pinned_host_to_device_async(
                                        device,
                                        &self.pinned_host_staging,
                                        host_offset,
                                        &region,
                                        0,
                                        byte_len,
                                    )
                                    .map_err(Qwen4CudaBackendError::CudaDriver)
                            }
                        },
                    )
            })
            .and_then(|()| {
                let next_cursor = if round.readout_kind == RoundReadoutKind::GpuSampled {
                    self.upload_sampling_metadata_async(device, stream, round, slot_base, cursor)?
                } else {
                    cursor
                };
                self.upload_slot_fragment_bindings_async(
                    device,
                    stream,
                    &round.slot_fragment_bindings,
                    slot_base,
                    next_cursor,
                )
            })
    }

    fn build_sampling_upload_arrays(
        PreparedRound {
            readout_row_indices,
            readout_destinations,
            ..
        }: &PreparedRound,
        max_disallowed_words: usize,
    ) -> Result<SamplingUploadArrays<'_>, Qwen4CudaBackendError> {
        let total_rows = readout_row_indices.len();
        let mut configs = Vec::with_capacity(total_rows);
        let mut disallowed_words: Vec<u32> = Vec::new();
        let mut masked_rows: Vec<MaskedRowBitmask<'_>> = Vec::new();

        readout_destinations
            .iter()
            .enumerate()
            .try_for_each(
                |(row_index, ReadoutDestination { target, .. })| match target {
                    ReadoutTarget::HighestLogit | ReadoutTarget::FullLogits => {
                        configs.push(RowSamplingConfig::unmasked_greedy());
                        Ok(())
                    }
                    ReadoutTarget::FilteredHighestLogit {
                        disallowed_token_ids,
                    } => u32::try_from(disallowed_words.len())
                        .ok()
                        .zip(u32::try_from(disallowed_token_ids.len()).ok())
                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                        .map(|(offset, count)| {
                            disallowed_words.extend(disallowed_token_ids.iter().copied());
                            configs.push(RowSamplingConfig {
                                mode: RowSamplingMode::Greedy,
                                sequence_position: 0,
                                has_allowed_bitmask: false,
                                disallowed_offset: offset,
                                disallowed_count: count,
                                speculative_draft_token_id: None,
                            });
                        }),
                    ReadoutTarget::SampledToken {
                        sampling,
                        allowed_token_mask,
                        disallowed_token_ids,
                        sequence_position,
                        speculative_draft_token_id,
                    } => u32::try_from(disallowed_words.len())
                        .ok()
                        .zip(u32::try_from(disallowed_token_ids.len()).ok())
                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                        .map(|(offset, count)| {
                            disallowed_words.extend(disallowed_token_ids.iter().copied());
                            let has_mask = allowed_token_mask.as_ref().is_some_and(|mask| {
                                masked_rows.push(MaskedRowBitmask {
                                    row_index,
                                    bit_words: &mask.bit_words,
                                });
                                true
                            });
                            configs.push(RowSamplingConfig {
                                mode: *sampling,
                                sequence_position: *sequence_position,
                                has_allowed_bitmask: has_mask,
                                disallowed_offset: offset,
                                disallowed_count: count,
                                speculative_draft_token_id: *speculative_draft_token_id,
                            });
                        }),
                },
            )
            .and_then(|()| {
                while configs.len() < total_rows {
                    configs.push(RowSamplingConfig::unmasked_greedy());
                }
                if disallowed_words.is_empty() {
                    disallowed_words.push(0);
                }
                if disallowed_words.len() > max_disallowed_words {
                    Err(Qwen4CudaBackendError::InvalidStep {
                        reason: "disallowed token count exceeds sampling buffer capacity",
                    })
                } else {
                    Ok(SamplingUploadArrays {
                        configs,
                        disallowed_words,
                        masked_rows,
                    })
                }
            })
    }

    fn metadata_upload_slices(
        StepMetadataDeviceRegions {
            token_ids: token_ids_region,
            token_slots: token_slots_region,
            token_positions: token_positions_region,
            token_page_table_offsets: token_pt_offsets_region,
            page_tables: page_tables_region,
            sequence_slots: sequence_slots_region,
            sequence_token_starts: sequence_token_starts_region,
            prefill_sequence_token_starts: prefill_sequence_token_starts_region,
            sequence_token_counts: sequence_token_counts_region,
            sequence_past_lengths: sequence_past_lengths_region,
            sequence_page_table_offsets: sequence_pt_offsets_region,
            conv_token_chunks: conv_token_chunks_region,
            delta_rule_chunks: delta_rule_chunks_region,
            readout_row_indices: readout_row_indices_region,
            selected_readout_row_indices: selected_readout_row_indices_region,
            selected_logit_union_token_ids: selected_logit_union_token_ids_region,
        }: StepMetadataDeviceRegions,
        PreparedRound {
            token_ids,
            token_slots,
            token_positions,
            token_page_table_offsets,
            page_tables,
            sequence_slots,
            sequence_token_starts,
            prefill_sequence_token_starts,
            sequence_token_counts,
            sequence_past_lengths,
            sequence_page_table_offsets,
            conv_token_chunks,
            delta_rule_chunks,
            readout_row_indices,
            selected_readout_row_indices,
            selected_logit_union_token_ids,
            ..
        }: &PreparedRound,
    ) -> [MetadataUploadSlice<'_>; METADATA_UPLOAD_SLICE_COUNT] {
        [
            MetadataUploadSlice {
                words: token_ids,
                region: token_ids_region,
            },
            MetadataUploadSlice {
                words: token_slots,
                region: token_slots_region,
            },
            MetadataUploadSlice {
                words: token_positions,
                region: token_positions_region,
            },
            MetadataUploadSlice {
                words: token_page_table_offsets,
                region: token_pt_offsets_region,
            },
            MetadataUploadSlice {
                words: page_tables,
                region: page_tables_region,
            },
            MetadataUploadSlice {
                words: sequence_slots,
                region: sequence_slots_region,
            },
            MetadataUploadSlice {
                words: sequence_token_starts,
                region: sequence_token_starts_region,
            },
            MetadataUploadSlice {
                words: prefill_sequence_token_starts,
                region: prefill_sequence_token_starts_region,
            },
            MetadataUploadSlice {
                words: sequence_token_counts,
                region: sequence_token_counts_region,
            },
            MetadataUploadSlice {
                words: sequence_past_lengths,
                region: sequence_past_lengths_region,
            },
            MetadataUploadSlice {
                words: sequence_page_table_offsets,
                region: sequence_pt_offsets_region,
            },
            MetadataUploadSlice {
                words: conv_token_chunks,
                region: conv_token_chunks_region,
            },
            MetadataUploadSlice {
                words: delta_rule_chunks,
                region: delta_rule_chunks_region,
            },
            MetadataUploadSlice {
                words: readout_row_indices,
                region: readout_row_indices_region,
            },
            MetadataUploadSlice {
                words: selected_readout_row_indices,
                region: selected_readout_row_indices_region,
            },
            MetadataUploadSlice {
                words: selected_logit_union_token_ids,
                region: selected_logit_union_token_ids_region,
            },
        ]
    }

    fn stage_sampling_upload_bytes(
        host_slice: &mut [u8],
        slot_base: usize,
        mut local_cursor: usize,
        mask_bytes_per_row: usize,
        SamplingUploadArrays {
            configs,
            disallowed_words,
            masked_rows,
        }: &SamplingUploadArrays<'_>,
    ) -> Result<StagedSamplingUpload, Qwen4CudaBackendError> {
        let configs_bytes_len = configs.len().saturating_mul(ROW_SAMPLING_CONFIG_BYTE_COUNT);
        let disallowed_bytes_len = disallowed_words.len().saturating_mul(size_of::<u32>());
        let mut mask_copies = Vec::with_capacity(masked_rows.len());

        let configs_end = local_cursor.saturating_add(configs_bytes_len);
        host_slice
            .get_mut(local_cursor..configs_end)
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .map(|configs_dst| {
                for (dst_chunk, config) in configs_dst
                    .as_chunks_mut::<ROW_SAMPLING_CONFIG_BYTE_COUNT>()
                    .0
                    .iter_mut()
                    .zip(configs)
                {
                    *dst_chunk = config.to_le_bytes();
                }
                local_cursor = configs_end;
            })
            .and_then(|()| {
                let disallowed_end = local_cursor.saturating_add(disallowed_bytes_len);
                host_slice
                    .get_mut(local_cursor..disallowed_end)
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .map(|disallowed_dst| {
                        for (dst_chunk, &word) in disallowed_dst
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(disallowed_words)
                        {
                            *dst_chunk = word.to_le_bytes();
                        }
                        local_cursor = disallowed_end;
                    })
            })
            .and_then(|()| {
                masked_rows.iter().try_for_each(
                    |&MaskedRowBitmask {
                         row_index,
                         bit_words,
                     }| {
                        let mask_end = local_cursor.saturating_add(mask_bytes_per_row);
                        host_slice
                            .get_mut(local_cursor..mask_end)
                            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                            .map(|mask_dst| {
                                mask_dst.fill(0);
                                for (dst_chunk, &word) in
                                    mask_dst.as_chunks_mut::<4>().0.iter_mut().zip(bit_words)
                                {
                                    *dst_chunk = word.to_le_bytes();
                                }
                                mask_copies.push(StagedRowBitmaskCopy {
                                    host_offset: slot_base.saturating_add(local_cursor),
                                    row_index,
                                });
                                local_cursor = mask_end;
                            })
                    },
                )
            })
            .map(|()| StagedSamplingUpload {
                mask_copies,
                next_cursor: local_cursor,
            })
    }

    fn upload_sampling_metadata_async(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        round: &PreparedRound,
        slot_base: usize,
        local_cursor: usize,
    ) -> Result<usize, Qwen4CudaBackendError> {
        let mask_bytes_per_row = self
            .vocabulary_bitmask_words
            .saturating_mul(size_of::<u32>());
        let max_disallowed_words = self
            .workspace
            .sampling_row_disallowed_token_ids
            .byte_count
            .checked_div(size_of::<u32>())
            .unwrap_or(0);
        Self::build_sampling_upload_arrays(round, max_disallowed_words).and_then(|upload| {
            let configs_bytes_len = upload
                .configs
                .len()
                .saturating_mul(ROW_SAMPLING_CONFIG_BYTE_COUNT);
            let disallowed_bytes_len = upload
                .disallowed_words
                .len()
                .saturating_mul(size_of::<u32>());
            let slot_end = slot_base.saturating_add(self.pinned_upload_slot_bytes);
            let configs_host_offset = slot_base.saturating_add(local_cursor);
            let disallowed_host_offset = configs_host_offset.saturating_add(configs_bytes_len);

            self.pinned_host_staging
                .as_mut_slice()
                .get_mut(slot_base..slot_end)
                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                .and_then(|host_slice| {
                    Self::stage_sampling_upload_bytes(
                        host_slice,
                        slot_base,
                        local_cursor,
                        mask_bytes_per_row,
                        &upload,
                    )
                })
                .and_then(
                    |StagedSamplingUpload {
                         mask_copies,
                         next_cursor,
                     }| {
                        stream
                            .copy_pinned_host_to_device_async(
                                device,
                                &self.pinned_host_staging,
                                configs_host_offset,
                                &self.workspace.sampling_row_configs,
                                0,
                                configs_bytes_len,
                            )
                            .and_then(|()| {
                                stream.copy_pinned_host_to_device_async(
                                    device,
                                    &self.pinned_host_staging,
                                    disallowed_host_offset,
                                    &self.workspace.sampling_row_disallowed_token_ids,
                                    0,
                                    disallowed_bytes_len,
                                )
                            })
                            .and_then(|()| {
                                mask_copies.into_iter().try_for_each(
                                    |StagedRowBitmaskCopy {
                                         host_offset,
                                         row_index,
                                     }| {
                                        stream.copy_pinned_host_to_device_async(
                                            device,
                                            &self.pinned_host_staging,
                                            host_offset,
                                            &self.workspace.sampling_row_allowed_bitmasks,
                                            row_index.saturating_mul(mask_bytes_per_row),
                                            mask_bytes_per_row,
                                        )
                                    },
                                )
                            })
                            .map_err(Qwen4CudaBackendError::CudaDriver)
                            .map(|()| next_cursor)
                    },
                )
        })
    }

    fn upload_slot_fragment_bindings_async(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        bindings: &[SlotFragmentBinding],
        slot_base: usize,
        local_cursor: usize,
    ) -> Result<(), Qwen4CudaBackendError> {
        if bindings.is_empty() {
            return Ok(());
        }
        let slot_table_bytes =
            (self.gdn_fragments_per_slot.get() as usize).saturating_mul(size_of::<u64>());
        let slot_end = slot_base.saturating_add(self.pinned_upload_slot_bytes);
        let unified_base_pointer = self.unified_pages_region.device_pointer;
        let page_stride_bytes = self.page_stride_bytes;
        let open_chunk_base_pointer = self.gdn_open_chunk_arena.device_pointer;
        let open_chunk_slot_bytes = self.open_chunk_slot_bytes;
        let mut copies = Vec::with_capacity(bindings.len());

        self.pinned_host_staging
            .as_mut_slice()
            .get_mut(slot_base..slot_end)
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .and_then(|host_slice| {
                bindings.iter().try_fold(
                    local_cursor,
                    |cursor,
                     SlotFragmentBinding {
                         slot,
                         recurrent_state_pages,
                     }| {
                        let binding_end = cursor.saturating_add(slot_table_bytes);
                        host_slice
                            .get_mut(cursor..binding_end)
                            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                            .and_then(|dst| {
                                encode_slot_fragment_addresses(
                                    &SlotFragmentAddressLayout {
                                        unified_base_pointer,
                                        page_stride_bytes,
                                        open_chunk_arena_base_pointer: open_chunk_base_pointer,
                                        open_chunk_slot_bytes,
                                        fragment_locations: &self.gdn_fragment_locations,
                                        open_chunk_fragment_offsets: &self
                                            .open_chunk_fragment_offsets,
                                    },
                                    *slot,
                                    recurrent_state_pages,
                                    dst,
                                )
                            })
                            .map(|()| {
                                copies.push((*slot, slot_base.saturating_add(cursor)));
                                binding_end
                            })
                    },
                )
            })
            .and_then(|_| {
                copies.into_iter().try_for_each(|(slot, host_offset)| {
                    stream
                        .copy_pinned_host_to_device_async(
                            device,
                            &self.pinned_host_staging,
                            host_offset,
                            &self.gdn_fragment_addresses,
                            (slot as usize).saturating_mul(slot_table_bytes),
                            slot_table_bytes,
                        )
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                })
            })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use mist_cuda_driver_api::cuda_device::CudaDevice;
    use mist_cuda_driver_api::cuda_pinned_host_allocation::CudaPinnedHostAllocation;

    use super::initialize_or_free_pinned_allocation;
    use crate::initialized_device_allocation::InitializedDeviceAllocation;
    use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

    #[test]
    fn failed_pool_initialization_frees_device_allocation_without_leak() {
        let device = CudaDevice::open_only_visible().unwrap();
        let allocation = device.allocate_memory(256).unwrap();
        let outcome =
            InitializedDeviceAllocation::<()>::initialize_or_free(&device, allocation, |_| {
                Err(Qwen4CudaBackendError::ByteSizeOverflow)
            });
        assert!(matches!(
            outcome,
            Err(Qwen4CudaBackendError::ByteSizeOverflow)
        ));
        device.close().unwrap();
        assert!(CudaDevice::verify_only_visible_released().is_ok());
    }

    #[test]
    fn failed_pool_initialization_frees_pinned_allocation_without_leak() {
        let device = CudaDevice::open_only_visible().unwrap();
        let allocation =
            CudaPinnedHostAllocation::new(&device, NonZeroUsize::new(256).unwrap()).unwrap();
        let outcome = initialize_or_free_pinned_allocation::<()>(&device, allocation, || {
            Err(Qwen4CudaBackendError::ByteSizeOverflow)
        });
        assert!(matches!(
            outcome,
            Err(Qwen4CudaBackendError::ByteSizeOverflow)
        ));
        device.close().unwrap();
        assert!(CudaDevice::verify_only_visible_released().is_ok());
    }
}
