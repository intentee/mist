use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_dtype_i64::i64_dtype::I64Dtype;
use mist_dtype_u8::u8_dtype::U8Dtype;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::constants::FULL_ATTENTION_HEAD_DIM;
use crate::constants::FULL_ATTENTION_KEY_VALUE_HEAD_COUNT;
use crate::constants::FULL_ATTENTION_QUERY_HEAD_COUNT;
use crate::constants::HIDDEN_SIZE;
use crate::constants::HYPER_CONNECTION_LOW_RANK;
use crate::constants::HYPER_CONNECTION_STREAM_COUNT;
use crate::constants::INDEXER_HEAD_DIM;
use crate::constants::INDEXER_KEY_HEAD_COUNT;
use crate::constants::INDEXER_QUERY_HEAD_COUNT;
use crate::constants::LAYER_COUNT;
use crate::constants::LINEAR_ATTENTION_CONV_KERNEL_SIZE;
use crate::constants::LINEAR_ATTENTION_KEY_HEAD_COUNT;
use crate::constants::LINEAR_ATTENTION_KEY_HEAD_DIM;
use crate::constants::LINEAR_ATTENTION_VALUE_HEAD_COUNT;
use crate::constants::LINEAR_ATTENTION_VALUE_HEAD_DIM;
use crate::constants::NVFP4_GROUP_SIZE;
use crate::constants::PLE_CONV_KERNEL_SIZE;
use crate::constants::PLE_EMBEDDING_DIM;
use crate::constants::PLE_LAYER_INDEX;
use crate::constants::PLE_MAX_NGRAM_ORDER;
use crate::constants::PLE_NGRAM_HEAD_COUNT;
use crate::constants::PLE_NGRAM_HEAD_DIM;
use crate::constants::PLE_NGRAM_ROWS_PER_SHARD;
use crate::constants::PLE_NGRAM_SHARD_COUNT;
use crate::constants::ROUTED_EXPERT_COUNT;
use crate::constants::ROUTED_EXPERT_INTERMEDIATE_SIZE;
use crate::constants::SHARED_EXPERT_INTERMEDIATE_SIZE;
use crate::constants::VISION_BLOCK_COUNT;
use crate::constants::VISION_HIDDEN_SIZE;
use crate::constants::VISION_INTERMEDIATE_SIZE;
use crate::constants::VISION_POSITION_EMBEDDING_COUNT;
use crate::constants::VOCABULARY_SIZE;
use crate::qwen4_layer_kind::Qwen4LayerKind;

/// Weight precision layout of a Qwen4-35B-A3B checkpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4CheckpointPrecision {
    /// Serving checkpoint: BF16 backbone, NVFP4 routed experts, FP8 E4M3 PLE n-gram shards.
    Nvfp4Mixed,
    /// Official reference checkpoint: BF16 backbone, fused BF16 routed experts, BF16 PLE n-gram shards.
    Bf16Reference,
}

impl Qwen4CheckpointPrecision {
    /// Builds the exhaustive consumed text and ignored vision/MTP tensor schemas for Qwen4-35B-A3B.
    #[must_use]
    pub fn tensor_schemas(self) -> ConsumedAndIgnoredTensorSchemas {
        let mut consumed = Vec::new();
        let mut ignored = Vec::new();

        Self::push_backbone_root_tensors(&mut consumed);

        for layer_index in 0..LAYER_COUNT {
            let layer_prefix = format!("model.language_model.layers.{layer_index}");
            Self::push_hyper_connection_tensors(
                &mut consumed,
                &format!("{layer_prefix}.attn_hyper_connection"),
            );
            Self::push_hyper_connection_tensors(
                &mut consumed,
                &format!("{layer_prefix}.mlp_hyper_connection"),
            );

            match Qwen4LayerKind::at_layer_index(layer_index as usize) {
                Qwen4LayerKind::LinearAttention => {
                    Self::push_gated_delta_net_tensors(&mut consumed, &layer_prefix);
                }
                Qwen4LayerKind::SparseFullAttention => {
                    Self::push_sparse_full_attention_tensors(&mut consumed, &layer_prefix);
                }
            }

            self.push_moe_tensors(&mut consumed, &layer_prefix);

            if layer_index == PLE_LAYER_INDEX {
                self.push_ple_tensors(&mut consumed, &layer_prefix);
            }
        }

        Self::push_ignored_vision_tensors(&mut ignored);
        Self::push_ignored_mtp_tensors(&mut ignored);

        ConsumedAndIgnoredTensorSchemas {
            consumed: TensorSchema { entries: consumed },
            ignored: TensorSchema { entries: ignored },
        }
    }

    const fn hidden_width() -> u64 {
        HIDDEN_SIZE as u64
    }

    const fn hyper_connection_width() -> u64 {
        (HIDDEN_SIZE as u64).saturating_mul(HYPER_CONNECTION_STREAM_COUNT as u64)
    }

    fn push(
        entries: &mut Vec<TensorSchemaEntry>,
        name: String,
        shape: Vec<u64>,
        dtype: &'static dyn Dtype,
    ) {
        entries.push(TensorSchemaEntry::new(name, shape, dtype));
    }

    fn push_backbone_root_tensors(entries: &mut Vec<TensorSchemaEntry>) {
        let vocabulary = u64::from(VOCABULARY_SIZE);
        Self::push(
            entries,
            "model.language_model.embed_tokens.weight".to_owned(),
            vec![vocabulary, Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            "lm_head.weight".to_owned(),
            vec![vocabulary, Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push_hyper_connection_mix_only_tensors(
            entries,
            "model.language_model.hyper_connection_mixer",
        );
    }

    fn push_gated_delta_net_tensors(entries: &mut Vec<TensorSchemaEntry>, layer_prefix: &str) {
        let key_dim = u64::from(LINEAR_ATTENTION_KEY_HEAD_COUNT)
            .saturating_mul(u64::from(LINEAR_ATTENTION_KEY_HEAD_DIM));
        let value_dim = u64::from(LINEAR_ATTENTION_VALUE_HEAD_COUNT)
            .saturating_mul(u64::from(LINEAR_ATTENTION_VALUE_HEAD_DIM));
        let qkv_dim = key_dim.saturating_mul(2).saturating_add(value_dim);
        let value_heads = u64::from(LINEAR_ATTENTION_VALUE_HEAD_COUNT);
        let conv_kernel = u64::from(LINEAR_ATTENTION_CONV_KERNEL_SIZE);
        let linear_prefix = format!("{layer_prefix}.linear_attn");

        Self::push(
            entries,
            format!("{linear_prefix}.A_log"),
            vec![value_heads],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{linear_prefix}.dt_bias"),
            vec![value_heads],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{linear_prefix}.conv1d.weight"),
            vec![qkv_dim, 1, conv_kernel],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{linear_prefix}.in_proj_a.weight"),
            vec![value_heads, Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{linear_prefix}.in_proj_b.weight"),
            vec![value_heads, Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{linear_prefix}.in_proj_qkv.weight"),
            vec![qkv_dim, Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{linear_prefix}.in_proj_z.weight"),
            vec![value_dim, Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{linear_prefix}.norm.weight"),
            vec![u64::from(LINEAR_ATTENTION_VALUE_HEAD_DIM)],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{linear_prefix}.out_proj.weight"),
            vec![Self::hidden_width(), value_dim],
            &Bf16Dtype,
        );
    }

    fn push_hyper_connection_mix_only_tensors(entries: &mut Vec<TensorSchemaEntry>, prefix: &str) {
        let hc_width = Self::hyper_connection_width();
        let low_rank = u64::from(HYPER_CONNECTION_LOW_RANK);
        Self::push(
            entries,
            format!("{prefix}.hc_norm.weight"),
            vec![hc_width],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{prefix}.input_mix_weight_down.weight"),
            vec![low_rank, hc_width],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{prefix}.input_mix_weight_up.weight"),
            vec![hc_width, low_rank],
            &Bf16Dtype,
        );
    }

    fn push_hyper_connection_tensors(entries: &mut Vec<TensorSchemaEntry>, prefix: &str) {
        Self::push_hyper_connection_mix_only_tensors(entries, prefix);
        Self::push(
            entries,
            format!("{prefix}.block_inject_weight.weight"),
            vec![
                u64::from(HYPER_CONNECTION_STREAM_COUNT),
                Self::hyper_connection_width(),
            ],
            &Bf16Dtype,
        );
    }

    fn push_ignored_mtp_tensors(entries: &mut Vec<TensorSchemaEntry>) {
        Self::push(
            entries,
            "mtp.fc_embedding.weight".to_owned(),
            vec![Self::hidden_width(), Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            "mtp.fc_hidden.weight".to_owned(),
            vec![Self::hidden_width(), Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            "mtp.pre_fc_norm_embedding.weight".to_owned(),
            vec![Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            "mtp.pre_fc_norm_hidden.weight".to_owned(),
            vec![Self::hyper_connection_width()],
            &Bf16Dtype,
        );
        Self::push_hyper_connection_mix_only_tensors(entries, "mtp.hyper_connection_mixer");
        Self::push_hyper_connection_tensors(entries, "mtp.layers.0.attn_hyper_connection");
        Self::push_hyper_connection_tensors(entries, "mtp.layers.0.mlp_hyper_connection");
        Self::push_sparse_full_attention_tensors(entries, "mtp.layers.0");
        Self::Bf16Reference.push_moe_tensors(entries, "mtp.layers.0");
    }

    fn push_ignored_vision_block_tensors(
        entries: &mut Vec<TensorSchemaEntry>,
        block_index: u32,
        vision_hidden: u64,
        vision_intermediate: u64,
        qkv_width: u64,
    ) {
        let block_prefix = format!("model.visual.blocks.{block_index}");
        Self::push(
            entries,
            format!("{block_prefix}.norm1.weight"),
            vec![vision_hidden],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{block_prefix}.norm1.bias"),
            vec![vision_hidden],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{block_prefix}.norm2.weight"),
            vec![vision_hidden],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{block_prefix}.norm2.bias"),
            vec![vision_hidden],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{block_prefix}.attn.qkv.weight"),
            vec![qkv_width, vision_hidden],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{block_prefix}.attn.qkv.bias"),
            vec![qkv_width],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{block_prefix}.attn.proj.weight"),
            vec![vision_hidden, vision_hidden],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{block_prefix}.attn.proj.bias"),
            vec![vision_hidden],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{block_prefix}.mlp.linear_fc1.weight"),
            vec![vision_intermediate, vision_hidden],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{block_prefix}.mlp.linear_fc1.bias"),
            vec![vision_intermediate],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{block_prefix}.mlp.linear_fc2.weight"),
            vec![vision_hidden, vision_intermediate],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{block_prefix}.mlp.linear_fc2.bias"),
            vec![vision_hidden],
            &Bf16Dtype,
        );
    }

    fn push_ignored_vision_tensors(entries: &mut Vec<TensorSchemaEntry>) {
        let vision_hidden = VISION_HIDDEN_SIZE;
        let vision_intermediate = VISION_INTERMEDIATE_SIZE;
        let merged_width = vision_hidden.saturating_mul(4);
        let qkv_width = vision_hidden.saturating_mul(3);

        Self::push(
            entries,
            "model.visual.patch_embed.proj.weight".to_owned(),
            vec![vision_hidden, 3, 2, 16, 16],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            "model.visual.patch_embed.proj.bias".to_owned(),
            vec![vision_hidden],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            "model.visual.pos_embed.weight".to_owned(),
            vec![VISION_POSITION_EMBEDDING_COUNT, vision_hidden],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            "model.visual.merger.norm.weight".to_owned(),
            vec![vision_hidden],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            "model.visual.merger.norm.bias".to_owned(),
            vec![vision_hidden],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            "model.visual.merger.linear_fc1.weight".to_owned(),
            vec![merged_width, merged_width],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            "model.visual.merger.linear_fc1.bias".to_owned(),
            vec![merged_width],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            "model.visual.merger.linear_fc2.weight".to_owned(),
            vec![Self::hidden_width(), merged_width],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            "model.visual.merger.linear_fc2.bias".to_owned(),
            vec![Self::hidden_width()],
            &Bf16Dtype,
        );

        for block_index in 0..VISION_BLOCK_COUNT {
            Self::push_ignored_vision_block_tensors(
                entries,
                block_index,
                vision_hidden,
                vision_intermediate,
                qkv_width,
            );
        }
    }

    fn push_moe_tensors(self, entries: &mut Vec<TensorSchemaEntry>, layer_prefix: &str) {
        let experts = u64::from(ROUTED_EXPERT_COUNT);
        let routed_intermediate = u64::from(ROUTED_EXPERT_INTERMEDIATE_SIZE);
        let shared_intermediate = u64::from(SHARED_EXPERT_INTERMEDIATE_SIZE);
        let mlp_prefix = format!("{layer_prefix}.mlp");

        Self::push(
            entries,
            format!("{mlp_prefix}.gate.weight"),
            vec![experts, Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{mlp_prefix}.shared_expert.gate_proj.weight"),
            vec![shared_intermediate, Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{mlp_prefix}.shared_expert.up_proj.weight"),
            vec![shared_intermediate, Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{mlp_prefix}.shared_expert.down_proj.weight"),
            vec![Self::hidden_width(), shared_intermediate],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{mlp_prefix}.shared_expert_gate.weight"),
            vec![1, Self::hidden_width()],
            &Bf16Dtype,
        );

        match self {
            Self::Bf16Reference => {
                Self::push(
                    entries,
                    format!("{mlp_prefix}.experts.gate_up_proj"),
                    vec![
                        experts,
                        routed_intermediate.saturating_mul(2),
                        Self::hidden_width(),
                    ],
                    &Bf16Dtype,
                );
                Self::push(
                    entries,
                    format!("{mlp_prefix}.experts.down_proj"),
                    vec![experts, Self::hidden_width(), routed_intermediate],
                    &Bf16Dtype,
                );
            }
            Self::Nvfp4Mixed => {
                Self::push_nvfp4_routed_expert_tensors(entries, &mlp_prefix, routed_intermediate);
            }
        }
    }

    fn push_nvfp4_routed_expert_tensors(
        entries: &mut Vec<TensorSchemaEntry>,
        mlp_prefix: &str,
        routed_intermediate: u64,
    ) {
        const HIDDEN_PACKED_COLUMNS: u64 = (HIDDEN_SIZE / 2) as u64;
        const HIDDEN_SCALE_COLUMNS: u64 = (HIDDEN_SIZE / NVFP4_GROUP_SIZE) as u64;
        const ROUTED_PACKED_COLUMNS: u64 = (ROUTED_EXPERT_INTERMEDIATE_SIZE / 2) as u64;
        const ROUTED_SCALE_COLUMNS: u64 =
            (ROUTED_EXPERT_INTERMEDIATE_SIZE / NVFP4_GROUP_SIZE) as u64;

        let projections = [
            (
                "gate_proj",
                routed_intermediate,
                HIDDEN_PACKED_COLUMNS,
                HIDDEN_SCALE_COLUMNS,
            ),
            (
                "up_proj",
                routed_intermediate,
                HIDDEN_PACKED_COLUMNS,
                HIDDEN_SCALE_COLUMNS,
            ),
            (
                "down_proj",
                Self::hidden_width(),
                ROUTED_PACKED_COLUMNS,
                ROUTED_SCALE_COLUMNS,
            ),
        ];
        for expert_index in 0..ROUTED_EXPERT_COUNT {
            let expert_prefix = format!("{mlp_prefix}.experts.{expert_index}");
            for (projection_name, rows, packed_columns, scale_columns) in projections {
                Self::push(
                    entries,
                    format!("{expert_prefix}.{projection_name}.weight"),
                    vec![rows, packed_columns],
                    &U8Dtype,
                );
                Self::push(
                    entries,
                    format!("{expert_prefix}.{projection_name}.weight_scale"),
                    vec![rows, scale_columns],
                    &F8E4m3Dtype,
                );
                Self::push(
                    entries,
                    format!("{expert_prefix}.{projection_name}.weight_scale_2"),
                    Vec::new(),
                    &F32Dtype,
                );
                Self::push(
                    entries,
                    format!("{expert_prefix}.{projection_name}.input_scale"),
                    Vec::new(),
                    &F32Dtype,
                );
            }
        }
    }

    fn push_ple_tensors(self, entries: &mut Vec<TensorSchemaEntry>, layer_prefix: &str) {
        let ple_dim = u64::from(PLE_EMBEDDING_DIM);
        let head_dim = u64::from(PLE_NGRAM_HEAD_DIM);
        let head_count = PLE_NGRAM_HEAD_COUNT as u64;
        let hc_width = Self::hyper_connection_width();
        let ple_prefix = format!("{layer_prefix}.ple");

        Self::push(
            entries,
            format!("{ple_prefix}.conv1d.weight"),
            vec![hc_width, 1, u64::from(PLE_CONV_KERNEL_SIZE)],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{ple_prefix}.key_proj.weight"),
            vec![hc_width, ple_dim],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{ple_prefix}.value_proj.weight"),
            vec![Self::hidden_width(), ple_dim],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{ple_prefix}.norm_conv.weight"),
            vec![hc_width],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{ple_prefix}.norm_key.weight"),
            vec![hc_width],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{ple_prefix}.norm_query.weight"),
            vec![hc_width],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{ple_prefix}.ple_embedding.layer_multipliers"),
            vec![u64::from(PLE_MAX_NGRAM_ORDER)],
            &I64Dtype,
        );
        Self::push(
            entries,
            format!("{ple_prefix}.ple_embedding.ngram_heads_offsets"),
            vec![head_count],
            &I64Dtype,
        );
        Self::push(
            entries,
            format!("{ple_prefix}.ple_embedding.ngram_heads_vocab_sizes"),
            vec![head_count],
            &I64Dtype,
        );

        let shard_dtype: &'static dyn Dtype = match self {
            Self::Nvfp4Mixed => {
                Self::push(
                    entries,
                    format!("{ple_prefix}.ple_embedding.ngram_embedding.weight_scale"),
                    vec![1],
                    &F32Dtype,
                );
                &F8E4m3Dtype
            }
            Self::Bf16Reference => &Bf16Dtype,
        };

        for shard_index in 0..PLE_NGRAM_SHARD_COUNT {
            Self::push(
                entries,
                format!("{ple_prefix}.ple_embedding.ngram_embedding.shard_{shard_index}.weight"),
                vec![PLE_NGRAM_ROWS_PER_SHARD, head_dim],
                shard_dtype,
            );
        }
    }

    fn push_sparse_full_attention_tensors(
        entries: &mut Vec<TensorSchemaEntry>,
        layer_prefix: &str,
    ) {
        let head_dim = u64::from(FULL_ATTENTION_HEAD_DIM);
        let query_width = u64::from(FULL_ATTENTION_QUERY_HEAD_COUNT).saturating_mul(head_dim);
        let kv_width = u64::from(FULL_ATTENTION_KEY_VALUE_HEAD_COUNT).saturating_mul(head_dim);
        let indexer_dim = u64::from(INDEXER_HEAD_DIM);
        let indexer_qk_width = u64::from(INDEXER_QUERY_HEAD_COUNT)
            .saturating_add(u64::from(INDEXER_KEY_HEAD_COUNT))
            .saturating_mul(indexer_dim);
        let attention_prefix = format!("{layer_prefix}.self_attn");

        Self::push(
            entries,
            format!("{attention_prefix}.q_proj.weight"),
            vec![query_width.saturating_mul(2), Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{attention_prefix}.k_proj.weight"),
            vec![kv_width, Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{attention_prefix}.v_proj.weight"),
            vec![kv_width, Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{attention_prefix}.o_proj.weight"),
            vec![Self::hidden_width(), query_width],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{attention_prefix}.q_norm.weight"),
            vec![head_dim],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{attention_prefix}.k_norm.weight"),
            vec![head_dim],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{attention_prefix}.indexer.index_qk_proj.weight"),
            vec![indexer_qk_width, Self::hidden_width()],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{attention_prefix}.indexer.q_layernorm.weight"),
            vec![indexer_dim],
            &Bf16Dtype,
        );
        Self::push(
            entries,
            format!("{attention_prefix}.indexer.k_layernorm.weight"),
            vec![indexer_dim],
            &Bf16Dtype,
        );
    }
}
