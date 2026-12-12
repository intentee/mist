use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::num::NonZeroUsize;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_argmax_slice_reduction::highest_vocabulary_logit_row::HighestVocabularyLogitRow;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_pinned_host_allocation::CudaPinnedHostAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::mid_segment_snapshot_saves::MidSegmentSnapshotSaves;
use mist_cuda_logit_sampling_kernels::constants::ROW_SAMPLING_CONFIG_BYTE_COUNT;
use mist_cuda_logit_sampling_kernels::constants::SAMPLED_LOGIT_RECORD_BYTE_COUNT;
use mist_cuda_logit_sampling_kernels::row_sampling_config::RowSamplingConfig;
use mist_cuda_qwen4_sparse_attention_kernels::constants::QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K;
use mist_cuda_qwen4_sparse_attention_kernels::constants::QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K_STRIDE_ELEMENTS;
use mist_cuda_routed_experts_kernels::constants::MULTI_BLOCK_EXPERT_GROUPING_MAX_BLOCKS;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_delta_rule_token_gate::delta_rule_token_gate::DeltaRuleTokenGate;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_segment_chunk::segment_chunk::SegmentChunk;
use mist_token_sampler::row_sampling_mode::RowSamplingMode;

use crate::arena_builder::ArenaBuilder;
use crate::arena_carver::ArenaCarver;
use crate::arena_slice_plan::ArenaSlicePlan;
use crate::gdn_layer_fragment_offsets::GdnLayerFragmentOffsets;
use crate::prepared_round::PreparedRound;
use crate::qsa_layer_kv_pages::QsaLayerKvPages;
use crate::qwen4_backend_capacity::Qwen4BackendCapacity;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::qwen4_model_dimensions::Qwen4ModelDimensions;
use crate::readout_destination::ReadoutDestination;
use crate::readout_target::ReadoutTarget;
use crate::round_readout_kind::RoundReadoutKind;
use crate::step_metadata_device_regions::StepMetadataDeviceRegions;
use crate::step_workspace_regions::StepWorkspaceRegions;

const METADATA_UPLOAD_SLICE_COUNT: usize = 13;

fn initialize_or_free_device_allocation<TValue>(
    device: &CudaDevice,
    allocation: CudaDeviceAllocation,
    initialize: impl FnOnce(&CudaDeviceRegion) -> Result<TValue, Qwen4CudaBackendError>,
) -> Result<InitializedDeviceAllocation<TValue>, Qwen4CudaBackendError> {
    match initialize(&allocation.region) {
        Ok(value) => Ok(InitializedDeviceAllocation { allocation, value }),
        Err(error) => {
            let _: Result<(), _> = device.free_memory(allocation);
            Err(error)
        }
    }
}

fn plan_kv_pool(
    builder: &mut ArenaBuilder,
    dimensions: &Qwen4ModelDimensions,
    capacity: &Qwen4BackendCapacity,
    total_kv_pages: NonZeroU32,
) -> Result<KvPoolPlan, Qwen4CudaBackendError> {
    let qsa_layers = dimensions.qsa_layer_count();
    let pages = total_kv_pages.get();
    let kv_heads = dimensions.full_attention_kv_head_count.get();
    let tokens_per_page = capacity.tokens_per_kv_page.get();
    let head_dim = dimensions.full_attention_head_dim.get();
    let key_blocks_per_page = capacity.key_blocks_per_kv_page(dimensions);
    let idx_dim = dimensions.indexer_head_dim.get();

    let mut layer_plans = Vec::with_capacity(qsa_layers as usize);
    for _ in 0..qsa_layers {
        let keys = builder.reserve_elements(
            &[pages, kv_heads, tokens_per_page, head_dim],
            size_of::<u16>(),
        );
        let values = builder.reserve_elements(
            &[pages, kv_heads, tokens_per_page, head_dim],
            size_of::<u16>(),
        );
        let compressed_keys =
            builder.reserve_elements(&[pages, key_blocks_per_page, idx_dim], size_of::<u16>());
        layer_plans.push(QsaKvLayerPlan {
            keys,
            values,
            compressed_keys,
        });
    }

    ArenaBuilder::checked_product_bytes(&[kv_heads, tokens_per_page, head_dim], size_of::<u16>())
        .and_then(|single_kv| {
            ArenaBuilder::checked_product_bytes(&[key_blocks_per_page, idx_dim], size_of::<u16>())
                .and_then(|idx_per_layer_page| {
                    single_kv
                        .checked_mul(2)
                        .and_then(|kv_per_layer| kv_per_layer.checked_add(idx_per_layer_page))
                        .and_then(|per_layer| per_layer.checked_mul(qsa_layers as usize))
                        .and_then(|total| u64::try_from(total).ok())
                        .and_then(NonZeroU64::new)
                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                })
        })
        .map(|bytes_per_kv_page| KvPoolPlan {
            layer_plans,
            bytes_per_kv_page,
        })
}

fn build_gdn_slot_layout(
    dimensions: &Qwen4ModelDimensions,
    GdnFragmentByteSizes {
        conv_state,
        value_head_state,
        open_chunk_rows,
        open_chunk_keys,
    }: GdnFragmentByteSizes,
) -> Result<GdnSlotLayout, Qwen4CudaBackendError> {
    let gdn_layers = dimensions.gdn_layer_count();
    let value_heads = dimensions.linear_attention_value_head_count.get();
    let key_heads = dimensions.linear_attention_key_head_count.get();
    let mut slot_builder = ArenaBuilder::default();
    let mut fragment_offsets_in_slot = Vec::new();
    let mut persistent_layer_starts = Vec::with_capacity(gdn_layers as usize);

    for _ in 0..gdn_layers {
        let conv_fragment = u32::try_from(fragment_offsets_in_slot.len()).unwrap_or(0);
        fragment_offsets_in_slot.push(slot_builder.reserve(conv_state).byte_offset);

        let first_value_head_fragment = u32::try_from(fragment_offsets_in_slot.len()).unwrap_or(0);
        for _ in 0..value_heads {
            fragment_offsets_in_slot.push(slot_builder.reserve(value_head_state).byte_offset);
        }

        persistent_layer_starts.push((conv_fragment, first_value_head_fragment));
    }

    slot_builder
        .total_bytes()
        .and_then(|persistent_gdn_slot_bytes| {
            let mut layer_fragments = Vec::with_capacity(gdn_layers as usize);

            for (conv_fragment, first_value_head_fragment) in persistent_layer_starts {
                let first_open_chunk_rows_fragment =
                    u32::try_from(fragment_offsets_in_slot.len()).unwrap_or(0);
                for _ in 0..value_heads {
                    fragment_offsets_in_slot
                        .push(slot_builder.reserve(open_chunk_rows).byte_offset);
                }

                let first_open_chunk_keys_fragment =
                    u32::try_from(fragment_offsets_in_slot.len()).unwrap_or(0);
                for _ in 0..key_heads {
                    fragment_offsets_in_slot
                        .push(slot_builder.reserve(open_chunk_keys).byte_offset);
                }

                layer_fragments.push(GdnLayerFragmentOffsets {
                    conv: conv_fragment,
                    first_value_head: first_value_head_fragment,
                    first_open_chunk_rows: first_open_chunk_rows_fragment,
                    first_open_chunk_keys: first_open_chunk_keys_fragment,
                });
            }

            u32::try_from(fragment_offsets_in_slot.len())
                .ok()
                .and_then(NonZeroU32::new)
                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                .and_then(|fragments_per_slot| {
                    slot_builder
                        .total_bytes()
                        .map(|gdn_slot_bytes| GdnSlotLayout {
                            persistent_gdn_slot_bytes,
                            gdn_slot_bytes,
                            fragments_per_slot,
                            fragment_offsets_in_slot,
                            layer_fragments,
                        })
                })
        })
}

fn plan_gdn_slot_layout(
    dimensions: &Qwen4ModelDimensions,
) -> Result<GdnSlotLayout, Qwen4CudaBackendError> {
    let tokens_per_chunk = DeltaRuleChunkCoefficients::tokens_per_chunk().get();
    let key_dim = dimensions.linear_attention_key_head_dim.get();
    let value_dim = dimensions.linear_attention_value_head_dim.get();

    ArenaBuilder::checked_product_bytes(
        &[
            dimensions
                .linear_attention_conv_kernel_size
                .get()
                .saturating_sub(1),
            dimensions.gdn_qkv_width(),
        ],
        size_of::<f32>(),
    )
    .and_then(|conv_state_bytes| {
        ArenaBuilder::checked_product_bytes(&[key_dim, value_dim], size_of::<f32>()).and_then(
            |value_head_state_bytes| {
                tokens_per_chunk
                    .checked_mul(value_dim)
                    .and_then(|elements| elements.checked_add(tokens_per_chunk))
                    .and_then(|elements| {
                        tokens_per_chunk
                            .checked_mul(tokens_per_chunk)
                            .and_then(|tri| elements.checked_add(tri))
                    })
                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    .and_then(|open_chunk_elements| {
                        ArenaBuilder::checked_product_bytes(
                            &[open_chunk_elements],
                            size_of::<f32>(),
                        )
                        .and_then(|open_chunk_rows_bytes| {
                            ArenaBuilder::checked_product_bytes(
                                &[tokens_per_chunk, key_dim],
                                size_of::<u16>(),
                            )
                            .and_then(|open_chunk_keys_bytes| {
                                build_gdn_slot_layout(
                                    dimensions,
                                    GdnFragmentByteSizes {
                                        conv_state: conv_state_bytes,
                                        value_head_state: value_head_state_bytes,
                                        open_chunk_rows: open_chunk_rows_bytes,
                                        open_chunk_keys: open_chunk_keys_bytes,
                                    },
                                )
                            })
                        })
                    })
            },
        )
    })
}

fn plan_recurrent_pool(
    builder: &mut ArenaBuilder,
    dimensions: &Qwen4ModelDimensions,
    active_slots: NonZeroU32,
    snapshot_slots: u32,
    total_slots: NonZeroU32,
    &GdnSlotLayout {
        persistent_gdn_slot_bytes,
        gdn_slot_bytes,
        fragments_per_slot,
        ..
    }: &GdnSlotLayout,
) -> Result<RecurrentPoolPlan, Qwen4CudaBackendError> {
    let slots = total_slots.get();
    gdn_slot_bytes
        .checked_mul(active_slots.get() as usize)
        .zip(persistent_gdn_slot_bytes.checked_mul(snapshot_slots as usize))
        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
        .map(|(active_gdn_bytes, snapshot_gdn_bytes)| {
            let active_gdn_slots_plan = builder.reserve(active_gdn_bytes);
            let snapshot_gdn_slots_plan = builder.reserve(snapshot_gdn_bytes);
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
            let mut qsa_tail_plans = Vec::with_capacity(qsa_layers as usize);
            for _ in 0..qsa_layers {
                qsa_tail_plans
                    .push(builder.reserve_elements(&[slots, tail_len, idx_dim], size_of::<u16>()));
            }
            let frag_table_plan = builder.reserve_elements(
                &[active_slots.get(), fragments_per_slot.get()],
                size_of::<u64>(),
            );

            let ple_slot_bytes = (dimensions.ple_conv_state_length() as usize)
                .saturating_mul(dimensions.hyper_width() as usize)
                .saturating_mul(size_of::<u16>());
            let qsa_tail_slot_bytes = (tail_len as usize)
                .saturating_mul(idx_dim as usize)
                .saturating_mul(size_of::<u16>());

            RecurrentPoolPlan {
                active_gdn_slots_plan,
                snapshot_gdn_slots_plan,
                ple_conv_plan,
                qsa_tail_plans,
                frag_table_plan,
                ple_slot_bytes,
                qsa_tail_slot_bytes,
            }
        })
}

fn plan_workspace_metadata(
    builder: &mut ArenaBuilder,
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

    let token_ids = builder.reserve_elements(&[tokens], size_of::<u32>());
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

    let metadata_bytes = readout_row_indices
        .byte_offset
        .saturating_add(readout_row_indices.byte_count)
        .saturating_sub(token_ids.byte_offset);

    let empty_seq_snap_starts = builder.reserve_elements(&[sequences], size_of::<u32>());
    let empty_seq_snap_counts = builder.reserve_elements(&[sequences], size_of::<u32>());
    let empty_snap_token_counts = builder.reserve_elements(&[1], size_of::<u32>());
    let empty_snap_fragments =
        builder.reserve_elements(&[gdn_fragments_per_slot.get()], size_of::<u64>());

    WorkspaceMetadataPlan {
        metadata_bytes,
        token_ids,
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

fn plan_workspace_moe_and_readout(
    builder: &mut ArenaBuilder,
    &Qwen4ModelDimensions {
        hidden_size,
        routed_expert_count,
        active_expert_count,
        routed_expert_intermediate_size,
        shared_expert_intermediate_size,
        vocabulary_size,
        ..
    }: &Qwen4ModelDimensions,
    &Qwen4BackendCapacity {
        max_tokens_per_step,
        logit_readout_row_capacity,
        ..
    }: &Qwen4BackendCapacity,
) -> Result<WorkspaceMoeAndReadoutPlan, Qwen4CudaBackendError> {
    let tokens = max_tokens_per_step.get();
    let hidden = hidden_size.get();
    let routed_inter = routed_expert_intermediate_size.get();
    let shared_inter = shared_expert_intermediate_size.get();
    let readout_rows = logit_readout_row_capacity.get();
    let vocab = vocabulary_size.get();
    let vocab_bit_words = vocab.div_ceil(u32::BITS).max(1);

    max_tokens_per_step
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

            WorkspaceMoeAndReadoutPlan {
                moe_router_logits: builder
                    .reserve_elements(&[tokens, routed_expert_count.get()], size_of::<f32>()),
                moe_token_experts: builder
                    .reserve_elements(&[max_assignments.get()], size_of::<u32>()),
                moe_routing_weights: builder
                    .reserve_elements(&[max_assignments.get()], size_of::<f32>()),
                moe_shared_gate_scales: builder.reserve_elements(&[tokens], size_of::<f32>()),
                moe_grouped_row_token_indices: builder
                    .reserve_elements(&[max_assignments.get()], size_of::<u32>()),
                moe_assignment_grouped_row_indices: builder
                    .reserve_elements(&[max_assignments.get()], size_of::<u32>()),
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
                moe_routed_gate_up: builder.reserve_elements(
                    &[max_assignments.get(), routed_inter.saturating_mul(2)],
                    size_of::<u16>(),
                ),
                moe_routed_swiglu_bf16: builder
                    .reserve_elements(&[max_assignments.get(), routed_inter], size_of::<u16>()),
                moe_routed_swiglu_packed: builder.reserve_elements(
                    &[max_assignments.get(), inter_nvfp4.packed_byte_count().get()],
                    size_of::<u8>(),
                ),
                moe_routed_swiglu_scales: builder.reserve_elements(
                    &[
                        max_assignments.get(),
                        inter_nvfp4.block_scale_byte_count().get(),
                    ],
                    size_of::<u8>(),
                ),
                moe_routed_down: builder
                    .reserve_elements(&[max_assignments.get(), hidden], size_of::<u16>()),
                moe_routed_combined: builder.reserve_elements(&[tokens, hidden], size_of::<u16>()),
                moe_shared_gate: builder
                    .reserve_elements(&[tokens, shared_inter], size_of::<u16>()),
                moe_shared_up: builder.reserve_elements(&[tokens, shared_inter], size_of::<u16>()),
                moe_shared_swiglu: builder
                    .reserve_elements(&[tokens, shared_inter], size_of::<u16>()),
                moe_shared_out: builder.reserve_elements(&[tokens, hidden], size_of::<u16>()),
                readout_hidden: builder.reserve_elements(&[readout_rows, hidden], size_of::<u16>()),
                logits_f32: builder.reserve_elements(&[readout_rows, vocab], size_of::<f32>()),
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
                sampled_logit_records: builder
                    .reserve_elements(&[readout_rows], SAMPLED_LOGIT_RECORD_BYTE_COUNT),
                vocabulary_token_bits: builder
                    .reserve_elements(&[vocab_bit_words], size_of::<u32>()),
            }
        })
}

fn plan_pool_counts(
    &Qwen4BackendCapacity {
        kv_page_count,
        recurrent_state_slot_count,
        recurrent_state_snapshot_slot_count,
        ..
    }: &Qwen4BackendCapacity,
) -> Result<PoolSlotCounts, Qwen4CudaBackendError> {
    kv_page_count
        .get()
        .checked_add(1)
        .and_then(NonZeroU32::new)
        .zip(
            recurrent_state_slot_count
                .get()
                .checked_add(1)
                .and_then(NonZeroU32::new),
        )
        .and_then(|(total_kv_pages, total_active_slots)| {
            total_active_slots
                .get()
                .checked_add(recurrent_state_snapshot_slot_count)
                .and_then(NonZeroU32::new)
                .map(|recurrent_slots| PoolSlotCounts {
                    kv_pages: total_kv_pages,
                    active_slots: total_active_slots,
                    recurrent_slots,
                })
        })
        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
}

fn plan_all_pools(
    dimensions: &Qwen4ModelDimensions,
    capacity: &Qwen4BackendCapacity,
) -> Result<AllPoolsPlan, Qwen4CudaBackendError> {
    plan_pool_counts(capacity).and_then(
        |PoolSlotCounts {
             kv_pages: total_kv_pages,
             active_slots: total_active_slots,
             recurrent_slots: total_slots,
         }| {
            let mut builder = ArenaBuilder::default();
            plan_kv_pool(&mut builder, dimensions, capacity, total_kv_pages).and_then(|kv| {
                plan_gdn_slot_layout(dimensions).and_then(|gdn_layout| {
                    plan_recurrent_pool(
                        &mut builder,
                        dimensions,
                        total_active_slots,
                        capacity.recurrent_state_snapshot_slot_count,
                        total_slots,
                        &gdn_layout,
                    )
                    .and_then(|recurrent| {
                        let metadata = plan_workspace_metadata(
                            &mut builder,
                            capacity,
                            gdn_layout.fragments_per_slot,
                        );
                        let attention = plan_workspace_attention(&mut builder, dimensions, capacity);
                        plan_workspace_moe_and_readout(&mut builder, dimensions, capacity).and_then(
                            |moe_readout| {
                                let workspace_byte_count = moe_readout
                                    .sampled_logit_records
                                    .byte_offset
                                    .saturating_add(moe_readout.sampled_logit_records.byte_count)
                                    .saturating_sub(metadata.token_ids.byte_offset);
                                let sampling_upload_bytes = moe_readout
                                    .sampling_row_allowed_bitmasks
                                    .byte_count
                                    .saturating_add(
                                        moe_readout.sampling_row_disallowed_token_ids.byte_count,
                                    )
                                    .saturating_add(moe_readout.sampling_row_configs.byte_count);
                                let readout_bytes = moe_readout
                                    .logits_f32
                                    .byte_count
                                    .max(moe_readout.highest_logits.byte_count)
                                    .max(moe_readout.sampled_logit_records.byte_count);
                                metadata
                                    .metadata_bytes
                                    .checked_add(sampling_upload_bytes)
                                    .and_then(|bytes| bytes.checked_next_multiple_of(256))
                                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                    .and_then(|pinned_upload_slot_bytes| {
                                        builder.total_bytes().and_then(|total_device_bytes| {
                                            pinned_upload_slot_bytes
                                                .checked_mul(2)
                                                .and_then(|readout_offset| {
                                                    readout_offset
                                                        .checked_add(readout_bytes)
                                                        .and_then(NonZeroUsize::new)
                                                        .map(|total| (readout_offset, total))
                                                })
                                                .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                                                .map(|(pinned_readout_offset_bytes, pinned_total_bytes)| {
                                                    AllPoolsPlan {
                                                        total_device_bytes,
                                                        workspace_byte_count,
                                                        total_kv_pages,
                                                        total_active_slots,
                                                        total_recurrent_slots: total_slots,
                                                        pinned_upload_slot_bytes,
                                                        pinned_readout_offset_bytes,
                                                        pinned_total_bytes,
                                                        kv,
                                                        recurrent,
                                                        gdn_layout,
                                                        workspace: WorkspacePlan {
                                                            metadata,
                                                            attention,
                                                            moe_readout,
                                                        },
                                                    }
                                                })
                                        })
                                    })
                            },
                        )
                    })
                })
            })
        })
}

fn carve_gdn_slot_regions_and_addresses(
    active_gdn_slots_region: &CudaDeviceRegion,
    snapshot_gdn_slots_region: &CudaDeviceRegion,
    GdnSlotLayout {
        persistent_gdn_slot_bytes,
        gdn_slot_bytes,
        fragments_per_slot,
        fragment_offsets_in_slot,
        ..
    }: &GdnSlotLayout,
    active_slots: NonZeroU32,
    snapshot_slots: u32,
) -> Result<CarvedGdnSlots, Qwen4CudaBackendError> {
    let mut active_gdn_slot_regions = Vec::with_capacity(active_slots.get() as usize);
    let mut snapshot_gdn_slot_regions = Vec::with_capacity(snapshot_slots as usize);
    let mut address_table_bytes = Vec::with_capacity(
        (active_slots.get() as usize)
            .saturating_mul(fragments_per_slot.get() as usize)
            .saturating_mul(size_of::<u64>()),
    );
    (0..(active_slots.get() as usize))
        .try_for_each(|slot| {
            let slot_offset = slot.saturating_mul(*gdn_slot_bytes);
            active_gdn_slots_region
                .sub_region(slot_offset, *gdn_slot_bytes)
                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                .map(|slot_region| {
                    let base_pointer = slot_region.device_pointer;
                    for &fragment_offset in fragment_offsets_in_slot {
                        let pointer = base_pointer.saturating_add(fragment_offset as u64);
                        address_table_bytes.extend_from_slice(&pointer.to_le_bytes());
                    }
                    active_gdn_slot_regions.push(slot_region);
                })
        })
        .and_then(|()| {
            (0..(snapshot_slots as usize)).try_for_each(|slot| {
                let slot_offset = slot.saturating_mul(*persistent_gdn_slot_bytes);
                snapshot_gdn_slots_region
                    .sub_region(slot_offset, *persistent_gdn_slot_bytes)
                    .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                    .map(|slot_region| {
                        snapshot_gdn_slot_regions.push(slot_region);
                    })
            })
        })
        .map(|()| CarvedGdnSlots {
            active_gdn_slot_regions,
            snapshot_gdn_slot_regions,
            address_table_bytes,
        })
}

fn initialize_pools(
    device: &CudaDevice,
    arena: &CudaDeviceRegion,
    AllPoolsPlan {
        kv: kv_plan,
        recurrent: recurrent_plan,
        gdn_layout,
        workspace: workspace_plan,
        ..
    }: &AllPoolsPlan,
    active_slots: NonZeroU32,
    snapshot_slots: u32,
    AllowedTokenIdSet { bit_words }: &AllowedTokenIdSet,
    vocabulary_size: u32,
) -> Result<InitializedPools, Qwen4CudaBackendError> {
    let mut carver = ArenaCarver::new(arena);
    let kv_layers: Vec<QsaLayerKvPages> = kv_plan
        .layer_plans
        .iter()
        .map(
            |&QsaKvLayerPlan {
                 keys,
                 values,
                 compressed_keys,
             }| QsaLayerKvPages {
                keys: carver.carve(keys),
                values: carver.carve(values),
                compressed_keys: carver.carve(compressed_keys),
            },
        )
        .collect();
    let active_gdn_slots_region = carver.carve(recurrent_plan.active_gdn_slots_plan);
    let snapshot_gdn_slots_region = carver.carve(recurrent_plan.snapshot_gdn_slots_plan);
    let gdn_fragment_addresses = carver.carve(recurrent_plan.frag_table_plan);
    let ple_conv_states = carver.carve(recurrent_plan.ple_conv_plan);
    let qsa_tail_states: Vec<CudaDeviceRegion> = recurrent_plan
        .qsa_tail_plans
        .iter()
        .map(|&plan| carver.carve(plan))
        .collect();
    let vocabulary_token_bits = carver.carve(workspace_plan.moe_readout.vocabulary_token_bits);
    let required_words = vocabulary_size.div_ceil(u32::BITS).max(1) as usize;
    let mut vocab_words = vec![0_u32; required_words];
    for (dst, &src) in vocab_words.iter_mut().zip(bit_words) {
        *dst = src;
    }
    let vocab_bytes: Vec<u8> = vocab_words.into_iter().flat_map(u32::to_le_bytes).collect();

    carver
        .finish()
        .and_then(|()| carve_workspace(arena, workspace_plan))
        .and_then(|ws| {
            carve_gdn_slot_regions_and_addresses(
                &active_gdn_slots_region,
                &snapshot_gdn_slots_region,
                gdn_layout,
                active_slots,
                snapshot_slots,
            )
            .and_then(
                |CarvedGdnSlots {
                     active_gdn_slot_regions,
                     snapshot_gdn_slot_regions,
                     address_table_bytes,
                 }| {
                    device
                        .zero_memory(&active_gdn_slots_region)
                        .and_then(|()| device.zero_memory(&snapshot_gdn_slots_region))
                        .and_then(|()| device.zero_memory(&ple_conv_states))
                        .and_then(|()| {
                            qsa_tail_states
                                .iter()
                                .try_for_each(|tail| device.zero_memory(tail))
                        })
                        .and_then(|()| {
                            device.copy_to_device(&gdn_fragment_addresses, 0, &address_table_bytes)
                        })
                        .and_then(|()| {
                            device.zero_memory(&ws.empty_mid_segment_saves.sequence_snapshot_starts)
                        })
                        .and_then(|()| {
                            device.zero_memory(&ws.empty_mid_segment_saves.sequence_snapshot_counts)
                        })
                        .and_then(|()| {
                            device.zero_memory(
                                &ws.empty_mid_segment_saves.snapshot_token_counts_in_segment,
                            )
                        })
                        .and_then(|()| {
                            device.copy_to_device(&vocabulary_token_bits, 0, &vocab_bytes)
                        })
                        .and_then(|()| {
                            device.zero_memory(&ws.empty_mid_segment_saves.fragment_addresses)
                        })
                        .and_then(|()| device.zero_memory(&ws.gdn_heads_out))
                        .and_then(|()| device.zero_memory(&ws.qsa_attn_out))
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                        .map(|()| InitializedPools {
                            kv_layers,
                            active_gdn_slot_regions,
                            snapshot_gdn_slot_regions,
                            gdn_fragment_addresses,
                            ple_conv_states,
                            qsa_tail_states,
                            vocabulary_token_bits,
                            workspace: ws,
                        })
                },
            )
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
    let mut c = ArenaCarver::new(arena);
    let metadata = StepMetadataDeviceRegions {
        token_ids: c.carve(meta.token_ids),
        token_positions: c.carve(meta.token_positions),
        token_page_table_offsets: c.carve(meta.token_page_table_offsets),
        page_tables: c.carve(meta.page_tables),
        sequence_slots: c.carve(meta.sequence_slots),
        sequence_token_starts: c.carve(meta.sequence_token_starts),
        prefill_sequence_token_starts: c.carve(meta.prefill_sequence_token_starts),
        sequence_token_counts: c.carve(meta.sequence_token_counts),
        sequence_past_lengths: c.carve(meta.sequence_past_lengths),
        sequence_page_table_offsets: c.carve(meta.sequence_page_table_offsets),
        conv_token_chunks: c.carve(meta.conv_token_chunks),
        delta_rule_chunks: c.carve(meta.delta_rule_chunks),
        readout_row_indices: c.carve(meta.readout_row_indices),
    };
    let empty_mid_segment_saves = MidSegmentSnapshotSaves {
        sequence_snapshot_starts: c.carve(meta.empty_seq_snap_starts),
        sequence_snapshot_counts: c.carve(meta.empty_seq_snap_counts),
        snapshot_token_counts_in_segment: c.carve(meta.empty_snap_token_counts),
        fragment_addresses: c.carve(meta.empty_snap_fragments),
        snapshot_capacity: NonZeroU32::MIN,
    };

    let workspace = StepWorkspaceRegions {
        metadata,
        empty_mid_segment_saves,
        embedded_rows: c.carve(attn.embedded_rows),
        hyper_states: c.carve(attn.hyper_states),
        hyper_normed: c.carve(attn.hyper_normed),
        hc_silu: c.carve(attn.hc_silu),
        block_input: c.carve(attn.block_input),
        block_output: c.carve(attn.block_output),
        ple_fp8_staging: c.carve(attn.ple_fp8_staging),
        ple_embeddings: c.carve(attn.ple_embeddings),
        ple_keys: c.carve(attn.ple_keys),
        ple_values: c.carve(attn.ple_values),
        ple_keys_normed: c.carve(attn.ple_keys_normed),
        ple_queries_normed: c.carve(attn.ple_queries_normed),
        ple_gated_values: c.carve(attn.ple_gated_values),
        ple_conv_input: c.carve(attn.ple_conv_input),
        gdn_qkv: c.carve(attn.gdn_qkv),
        gdn_z: c.carve(attn.gdn_z),
        gdn_a: c.carve(attn.gdn_a),
        gdn_b: c.carve(attn.gdn_b),
        gdn_convolved: c.carve(attn.gdn_convolved),
        gdn_token_gates: c.carve(attn.gdn_token_gates),
        gdn_norm_q: c.carve(attn.gdn_norm_q),
        gdn_norm_k: c.carve(attn.gdn_norm_k),
        gdn_residual_weights: c.carve(attn.gdn_residual_weights),
        gdn_query_coefficients: c.carve(attn.gdn_query_coefficients),
        gdn_decays_to_chunk_end: c.carve(attn.gdn_decays_to_chunk_end),
        gdn_decays_since_chunk_start: c.carve(attn.gdn_decays_since_chunk_start),
        gdn_heads_out: c.carve(attn.gdn_heads_out),
        gdn_gated_out: c.carve(attn.gdn_gated_out),
        qsa_q_gate: c.carve(attn.qsa_q_gate),
        qsa_k: c.carve(attn.qsa_k),
        qsa_v: c.carve(attn.qsa_v),
        qsa_prepared_q: c.carve(attn.qsa_prepared_q),
        qsa_gate: c.carve(attn.qsa_gate),
        qsa_index_qk: c.carve(attn.qsa_index_qk),
        qsa_index_q: c.carve(attn.qsa_index_q),
        qsa_selected_counts: c.carve(attn.qsa_selected_counts),
        qsa_selected_indices: c.carve(attn.qsa_selected_indices),
        qsa_split_k_scratch: c.carve(attn.qsa_split_k_scratch),
        qsa_attn_out: c.carve(attn.qsa_attn_out),
        moe_router_logits: c.carve(moe.moe_router_logits),
        moe_token_experts: c.carve(moe.moe_token_experts),
        moe_routing_weights: c.carve(moe.moe_routing_weights),
        moe_shared_gate_scales: c.carve(moe.moe_shared_gate_scales),
        moe_grouped_row_token_indices: c.carve(moe.moe_grouped_row_token_indices),
        moe_assignment_grouped_row_indices: c.carve(moe.moe_assignment_grouped_row_indices),
        moe_block_histograms: c.carve(moe.moe_block_histograms),
        moe_tile_experts: c.carve(moe.moe_tile_experts),
        moe_tile_first_rows: c.carve(moe.moe_tile_first_rows),
        moe_tile_row_counts: c.carve(moe.moe_tile_row_counts),
        moe_tile_count: c.carve(moe.moe_tile_count),
        moe_quantized_input_packed: c.carve(moe.moe_quantized_input_packed),
        moe_quantized_input_scales: c.carve(moe.moe_quantized_input_scales),
        moe_routed_gate_up: c.carve(moe.moe_routed_gate_up),
        moe_routed_swiglu_bf16: c.carve(moe.moe_routed_swiglu_bf16),
        moe_routed_swiglu_packed: c.carve(moe.moe_routed_swiglu_packed),
        moe_routed_swiglu_scales: c.carve(moe.moe_routed_swiglu_scales),
        moe_routed_down: c.carve(moe.moe_routed_down),
        moe_routed_combined: c.carve(moe.moe_routed_combined),
        moe_shared_gate: c.carve(moe.moe_shared_gate),
        moe_shared_up: c.carve(moe.moe_shared_up),
        moe_shared_swiglu: c.carve(moe.moe_shared_swiglu),
        moe_shared_out: c.carve(moe.moe_shared_out),
        readout_hidden: c.carve(moe.readout_hidden),
        logits_f32: c.carve(moe.logits_f32),
        highest_logits: c.carve(moe.highest_logits),
        sampling_row_allowed_bitmasks: c.carve(moe.sampling_row_allowed_bitmasks),
        sampling_row_disallowed_token_ids: c.carve(moe.sampling_row_disallowed_token_ids),
        sampling_row_configs: c.carve(moe.sampling_row_configs),
        sampled_logit_records: c.carve(moe.sampled_logit_records),
    };
    c.finish().map(|()| workspace)
}

struct CarvedGdnSlots {
    active_gdn_slot_regions: Vec<CudaDeviceRegion>,
    snapshot_gdn_slot_regions: Vec<CudaDeviceRegion>,
    address_table_bytes: Vec<u8>,
}

struct GdnFragmentByteSizes {
    conv_state: usize,
    value_head_state: usize,
    open_chunk_rows: usize,
    open_chunk_keys: usize,
}

struct InitializedDeviceAllocation<TValue> {
    allocation: CudaDeviceAllocation,
    value: TValue,
}

struct GdnSlotLayout {
    persistent_gdn_slot_bytes: usize,
    gdn_slot_bytes: usize,
    fragments_per_slot: NonZeroU32,
    fragment_offsets_in_slot: Vec<usize>,
    layer_fragments: Vec<GdnLayerFragmentOffsets>,
}

struct QsaKvLayerPlan {
    keys: ArenaSlicePlan,
    values: ArenaSlicePlan,
    compressed_keys: ArenaSlicePlan,
}

struct KvPoolPlan {
    layer_plans: Vec<QsaKvLayerPlan>,
    bytes_per_kv_page: NonZeroU64,
}

struct RecurrentPoolPlan {
    active_gdn_slots_plan: ArenaSlicePlan,
    snapshot_gdn_slots_plan: ArenaSlicePlan,
    ple_conv_plan: ArenaSlicePlan,
    qsa_tail_plans: Vec<ArenaSlicePlan>,
    frag_table_plan: ArenaSlicePlan,
    ple_slot_bytes: usize,
    qsa_tail_slot_bytes: usize,
}

struct InitializedPools {
    kv_layers: Vec<QsaLayerKvPages>,
    active_gdn_slot_regions: Vec<CudaDeviceRegion>,
    snapshot_gdn_slot_regions: Vec<CudaDeviceRegion>,
    gdn_fragment_addresses: CudaDeviceRegion,
    ple_conv_states: CudaDeviceRegion,
    qsa_tail_states: Vec<CudaDeviceRegion>,
    vocabulary_token_bits: CudaDeviceRegion,
    workspace: StepWorkspaceRegions,
}

struct WorkspaceMetadataPlan {
    metadata_bytes: usize,
    token_ids: ArenaSlicePlan,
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
    readout_hidden: ArenaSlicePlan,
    logits_f32: ArenaSlicePlan,
    highest_logits: ArenaSlicePlan,
    sampling_row_allowed_bitmasks: ArenaSlicePlan,
    sampling_row_disallowed_token_ids: ArenaSlicePlan,
    sampling_row_configs: ArenaSlicePlan,
    sampled_logit_records: ArenaSlicePlan,
    vocabulary_token_bits: ArenaSlicePlan,
}

struct WorkspacePlan {
    metadata: WorkspaceMetadataPlan,
    attention: WorkspaceAttentionPlan,
    moe_readout: WorkspaceMoeAndReadoutPlan,
}

struct PoolSlotCounts {
    kv_pages: NonZeroU32,
    active_slots: NonZeroU32,
    recurrent_slots: NonZeroU32,
}

struct AllPoolsPlan {
    total_device_bytes: usize,
    workspace_byte_count: usize,
    total_kv_pages: NonZeroU32,
    total_active_slots: NonZeroU32,
    total_recurrent_slots: NonZeroU32,
    pinned_upload_slot_bytes: usize,
    pinned_readout_offset_bytes: usize,
    pinned_total_bytes: NonZeroUsize,
    kv: KvPoolPlan,
    recurrent: RecurrentPoolPlan,
    gdn_layout: GdnSlotLayout,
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

/// Static dual-pool device memory, pre-sized step workspace, and double-buffered pinned host staging
/// for round metadata, GPU sampling parameters, and logit readouts.
#[derive(Debug)]
pub struct Qwen4DevicePools {
    device_allocation: CudaDeviceAllocation,
    workspace_byte_count: usize,
    pub pinned_host_staging: CudaPinnedHostAllocation,
    pub kv_layers: Vec<QsaLayerKvPages>,
    pub total_kv_pages: NonZeroU32,
    pub dummy_kv_page: u32,
    pub total_active_slots: NonZeroU32,
    pub total_recurrent_slots: NonZeroU32,
    pub dummy_active_slot: u32,
    pub bytes_per_kv_page: NonZeroU64,
    pub active_gdn_slot_byte_count: usize,
    pub persistent_gdn_slot_byte_count: usize,
    pub active_gdn_slot_regions: Vec<CudaDeviceRegion>,
    pub snapshot_gdn_slot_regions: Vec<CudaDeviceRegion>,
    pub gdn_fragment_addresses: CudaDeviceRegion,
    pub gdn_fragments_per_slot: NonZeroU32,
    pub gdn_layer_fragments: Vec<GdnLayerFragmentOffsets>,
    pub ple_conv_states: CudaDeviceRegion,
    pub ple_slot_bytes: usize,
    pub qsa_tail_states: Vec<CudaDeviceRegion>,
    pub qsa_tail_slot_bytes: usize,
    pub vocabulary_token_bits: CudaDeviceRegion,
    pub vocabulary_bitmask_words: usize,
    pub workspace: StepWorkspaceRegions,
    pub pinned_upload_slot_bytes: usize,
    pub pinned_readout_offset_bytes: usize,
    active_upload_slot: usize,
}

impl Qwen4DevicePools {
    pub fn allocate(
        device: &CudaDevice,
        dimensions: &Qwen4ModelDimensions,
        capacity: &Qwen4BackendCapacity,
        vocabulary_token_ids: &AllowedTokenIdSet,
    ) -> Result<Self, Qwen4CudaBackendError> {
        let vocabulary_bitmask_words =
            dimensions.vocabulary_size.get().div_ceil(u32::BITS).max(1) as usize;
        plan_all_pools(dimensions, capacity).and_then(|plan| {
            CudaPinnedHostAllocation::new(device, plan.pinned_total_bytes)
                .map_err(Qwen4CudaBackendError::CudaDriver)
                .and_then(|pinned_host_staging| {
                    device
                        .allocate_memory(plan.total_device_bytes)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                        .and_then(|device_allocation| {
                            initialize_or_free_device_allocation(
                                device,
                                device_allocation,
                                |region| {
                                    initialize_pools(
                                        device,
                                        region,
                                        &plan,
                                        plan.total_active_slots,
                                        capacity.recurrent_state_snapshot_slot_count,
                                        vocabulary_token_ids,
                                        dimensions.vocabulary_size.get(),
                                    )
                                },
                            )
                            .map(
                                |InitializedDeviceAllocation {
                                     allocation: device_allocation,
                                     value:
                                         InitializedPools {
                                             kv_layers,
                                             active_gdn_slot_regions,
                                             snapshot_gdn_slot_regions,
                                             gdn_fragment_addresses,
                                             ple_conv_states,
                                             qsa_tail_states,
                                             vocabulary_token_bits,
                                             workspace,
                                         },
                                 }| Self {
                                    device_allocation,
                                    workspace_byte_count: plan.workspace_byte_count,
                                    pinned_host_staging,
                                    kv_layers,
                                    total_kv_pages: plan.total_kv_pages,
                                    dummy_kv_page: capacity.kv_page_count.get(),
                                    total_active_slots: plan.total_active_slots,
                                    total_recurrent_slots: plan.total_recurrent_slots,
                                    dummy_active_slot: capacity.recurrent_state_slot_count.get(),
                                    bytes_per_kv_page: plan.kv.bytes_per_kv_page,
                                    active_gdn_slot_byte_count: plan.gdn_layout.gdn_slot_bytes,
                                    persistent_gdn_slot_byte_count: plan
                                        .gdn_layout
                                        .persistent_gdn_slot_bytes,
                                    active_gdn_slot_regions,
                                    snapshot_gdn_slot_regions,
                                    gdn_fragment_addresses,
                                    gdn_fragments_per_slot: plan.gdn_layout.fragments_per_slot,
                                    gdn_layer_fragments: plan.gdn_layout.layer_fragments,
                                    ple_conv_states,
                                    ple_slot_bytes: plan.recurrent.ple_slot_bytes,
                                    qsa_tail_states,
                                    qsa_tail_slot_bytes: plan.recurrent.qsa_tail_slot_bytes,
                                    vocabulary_token_bits,
                                    vocabulary_bitmask_words,
                                    workspace,
                                    pinned_upload_slot_bytes: plan.pinned_upload_slot_bytes,
                                    pinned_readout_offset_bytes: plan.pinned_readout_offset_bytes,
                                    active_upload_slot: 0,
                                },
                            )
                        })
                })
        })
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

    pub const fn pinned_host_bytes(&self) -> u64 {
        self.pinned_host_staging.byte_count() as u64
    }

    pub fn qwen4_35b_a3b_device_byte_count(
        active_slots: NonZeroU32,
    ) -> Result<u64, Qwen4CudaBackendError> {
        let dims = Qwen4ModelDimensions::qwen4_35b_a3b();
        let capacity = Qwen4BackendCapacity::for_qwen4_35b_a3b_active_slots(active_slots);
        plan_all_pools(&dims, &capacity).map(
            |AllPoolsPlan {
                 total_device_bytes, ..
             }| total_device_bytes as u64,
        )
    }

    pub const fn total_recurrent_slot_bytes(&self) -> u64 {
        let qsa_tail_total =
            (self.qsa_tail_states.len() as u64).saturating_mul(self.qsa_tail_slot_bytes as u64);
        (self.active_gdn_slot_byte_count as u64)
            .saturating_add(self.ple_slot_bytes as u64)
            .saturating_add(qsa_tail_total)
    }

    pub const fn total_recurrent_snapshot_slot_bytes(&self) -> u64 {
        let qsa_tail_total =
            (self.qsa_tail_states.len() as u64).saturating_mul(self.qsa_tail_slot_bytes as u64);
        (self.persistent_gdn_slot_byte_count as u64)
            .saturating_add(self.ple_slot_bytes as u64)
            .saturating_add(qsa_tail_total)
    }

    /// Copies per-round metadata and optional GPU sampling inputs into the active double-buffered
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
        self.active_upload_slot = usize::from(self.active_upload_slot == 0);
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
                if round.readout_kind == RoundReadoutKind::GpuSampled {
                    self.upload_sampling_metadata_async(device, stream, round, slot_base, cursor)
                } else {
                    Ok(())
                }
            })
    }

    pub const fn workspace_bytes(&self) -> u64 {
        self.workspace_byte_count as u64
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
                        configs.push(RowSamplingConfig::greedy_dummy());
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
                            });
                        }),
                    ReadoutTarget::SampledToken {
                        sampling,
                        allowed_token_mask,
                        disallowed_token_ids,
                        sequence_position,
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
                            });
                        }),
                },
            )
            .and_then(|()| {
                while configs.len() < total_rows {
                    configs.push(RowSamplingConfig::greedy_dummy());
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
        }: StepMetadataDeviceRegions,
        PreparedRound {
            token_ids,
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
            ..
        }: &PreparedRound,
    ) -> [MetadataUploadSlice<'_>; METADATA_UPLOAD_SLICE_COUNT] {
        [
            MetadataUploadSlice {
                words: token_ids,
                region: token_ids_region,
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
    ) -> Result<Vec<StagedRowBitmaskCopy>, Qwen4CudaBackendError> {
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
            .map(|()| mask_copies)
    }

    fn upload_sampling_metadata_async(
        &mut self,
        device: &CudaDevice,
        stream: &CudaStream,
        round: &PreparedRound,
        slot_base: usize,
        local_cursor: usize,
    ) -> Result<(), Qwen4CudaBackendError> {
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
                .and_then(|mask_copies| {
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
                })
        })
    }
}

#[cfg(test)]
mod tests {
    use mist_cuda_driver_api::cuda_device::CudaDevice;

    use super::initialize_or_free_device_allocation;
    use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

    #[test]
    fn failed_pool_initialization_frees_device_allocation_without_leak() {
        let device = CudaDevice::open_only_visible().unwrap();
        let allocation = device.allocate_memory(256).unwrap();
        let outcome = initialize_or_free_device_allocation::<()>(&device, allocation, |_| {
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
