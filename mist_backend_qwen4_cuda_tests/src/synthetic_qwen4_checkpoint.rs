use std::array;
use std::fs::OpenOptions;
use std::path::PathBuf;
use std::slice;

use tempfile::TempDir;

use mist_backend_qwen4_cuda::qwen4_model_dimensions::Qwen4ModelDimensions;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_dtype_i64::i64_dtype::I64Dtype;
use mist_dtype_u8::u8_dtype::U8Dtype;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_qwen4_checkpoint_schema::qwen4_layer_kind::Qwen4LayerKind;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_safetensors_shard_writer::safetensors_shard_writer::SafetensorsShardWriter;
use mist_split_mix64::split_mix64::SplitMix64;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::qwen4_cuda_backend_test_error::Qwen4CudaBackendTestError;
use crate::synthetic_tensor_mutation::SyntheticTensorMutation;

fn next_small_f32(rng: &mut SplitMix64, scale: f32) -> f32 {
    let raw = u16::try_from(rng.next_u64() >> 48).unwrap_or(0);
    let unit = f32::from(raw) / f32::from(u16::MAX);
    unit.mul_add(2.0, -1.0) * scale
}

fn push_tensor(
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    name: String,
    shape: Vec<u64>,
    dtype: &'static dyn Dtype,
    bytes: Vec<u8>,
) {
    entries.push(TensorSchemaEntry::new(name.clone(), shape, dtype));
    tensors.push(NamedTensorBytes { name, bytes });
}

fn push_bf16_matrix(
    rng: &mut SplitMix64,
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    name: &str,
    shape: &[u64],
    scale: f32,
) {
    let count = shape.iter().copied().fold(1_usize, |acc, dim| {
        acc.saturating_mul(usize::try_from(dim).unwrap_or(0))
    });
    let values: Vec<f32> = (0..count).map(|_| next_small_f32(rng, scale)).collect();
    let bytes = Bf16Dtype.encode_from_f32(&values);
    push_tensor(
        entries,
        tensors,
        name.to_owned(),
        shape.to_vec(),
        &Bf16Dtype,
        bytes,
    );
}

fn push_hc_mix(
    rng: &mut SplitMix64,
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    &Qwen4ModelDimensions {
        hidden_size,
        hyper_connection_stream_count,
        hyper_connection_low_rank,
        ..
    }: &Qwen4ModelDimensions,
    prefix: &str,
) {
    let hc_w =
        u64::from(hidden_size.get()).saturating_mul(u64::from(hyper_connection_stream_count.get()));
    let low = u64::from(hyper_connection_low_rank.get());
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.hc_norm.weight"),
        &[hc_w],
        0.05,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.input_mix_weight_down.weight"),
        &[low, hc_w],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.input_mix_weight_up.weight"),
        &[hc_w, low],
        0.1,
    );
}

fn push_hc(
    rng: &mut SplitMix64,
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    dims: &Qwen4ModelDimensions,
    prefix: &str,
) {
    push_hc_mix(rng, entries, tensors, dims, prefix);
    let hc_w = u64::from(dims.hidden_size.get())
        .saturating_mul(u64::from(dims.hyper_connection_stream_count.get()));
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.block_inject_weight.weight"),
        &[u64::from(dims.hyper_connection_stream_count.get()), hc_w],
        0.1,
    );
}

fn push_gdn(
    rng: &mut SplitMix64,
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    &Qwen4ModelDimensions {
        hidden_size,
        linear_attention_key_head_count,
        linear_attention_key_head_dim,
        linear_attention_value_head_count,
        linear_attention_value_head_dim,
        linear_attention_conv_kernel_size,
        ..
    }: &Qwen4ModelDimensions,
    layer_prefix: &str,
) {
    let hidden = u64::from(hidden_size.get());
    let key_w = u64::from(linear_attention_key_head_count.get())
        .saturating_mul(u64::from(linear_attention_key_head_dim.get()));
    let val_w = u64::from(linear_attention_value_head_count.get())
        .saturating_mul(u64::from(linear_attention_value_head_dim.get()));
    let qkv_w = key_w.saturating_mul(2).saturating_add(val_w);
    let v_heads = u64::from(linear_attention_value_head_count.get());
    let conv_k = u64::from(linear_attention_conv_kernel_size.get());
    let prefix = format!("{layer_prefix}.linear_attn");

    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.A_log"),
        &[v_heads],
        0.2,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.dt_bias"),
        &[v_heads],
        0.2,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.conv1d.weight"),
        &[qkv_w, 1, conv_k],
        0.15,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.in_proj_qkv.weight"),
        &[qkv_w, hidden],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.in_proj_z.weight"),
        &[val_w, hidden],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.in_proj_a.weight"),
        &[v_heads, hidden],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.in_proj_b.weight"),
        &[v_heads, hidden],
        0.1,
    );
    let norm_values = vec![1.0_f32; linear_attention_value_head_dim.get() as usize];
    push_tensor(
        entries,
        tensors,
        format!("{prefix}.norm.weight"),
        vec![u64::from(linear_attention_value_head_dim.get())],
        &Bf16Dtype,
        Bf16Dtype.encode_from_f32(&norm_values),
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.out_proj.weight"),
        &[hidden, val_w],
        0.1,
    );
}

fn push_qsa(
    rng: &mut SplitMix64,
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    &Qwen4ModelDimensions {
        hidden_size,
        full_attention_head_dim,
        full_attention_query_head_count,
        full_attention_kv_head_count,
        indexer_query_head_count,
        indexer_head_dim,
        ..
    }: &Qwen4ModelDimensions,
    layer_prefix: &str,
) {
    let hidden = u64::from(hidden_size.get());
    let head_dim = u64::from(full_attention_head_dim.get());
    let q_w = u64::from(full_attention_query_head_count.get()).saturating_mul(head_dim);
    let kv_w = u64::from(full_attention_kv_head_count.get()).saturating_mul(head_dim);
    let idx_dim = u64::from(indexer_head_dim.get());
    let idx_qk_w = u64::from(indexer_query_head_count.get())
        .saturating_add(1)
        .saturating_mul(idx_dim);
    let prefix = format!("{layer_prefix}.self_attn");

    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.q_proj.weight"),
        &[q_w.saturating_mul(2), hidden],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.k_proj.weight"),
        &[kv_w, hidden],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.v_proj.weight"),
        &[kv_w, hidden],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.o_proj.weight"),
        &[hidden, q_w],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.q_norm.weight"),
        &[head_dim],
        0.05,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.k_norm.weight"),
        &[head_dim],
        0.05,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.indexer.index_qk_proj.weight"),
        &[idx_qk_w, hidden],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.indexer.q_layernorm.weight"),
        &[idx_dim],
        0.05,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.indexer.k_layernorm.weight"),
        &[idx_dim],
        0.05,
    );
}

fn push_nvfp4_experts(
    rng: &mut SplitMix64,
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    &Qwen4ModelDimensions {
        hidden_size,
        routed_expert_count,
        routed_expert_intermediate_size,
        ..
    }: &Qwen4ModelDimensions,
    mlp_prefix: &str,
) {
    let hidden = u64::from(hidden_size.get());
    let inter = u64::from(routed_expert_intermediate_size.get());
    let specs = [
        ("gate_proj", inter, hidden / 2, hidden / 16),
        ("up_proj", inter, hidden / 2, hidden / 16),
        ("down_proj", hidden, inter / 2, inter / 16),
    ];

    for expert in 0..routed_expert_count.get() {
        let ep = format!("{mlp_prefix}.experts.{expert}");
        for (proj, rows, packed_cols, scale_cols) in specs {
            let packed_len = usize::try_from(rows.saturating_mul(packed_cols)).unwrap_or(0);
            let packed_bytes: Vec<u8> = (0..packed_len)
                .map(|_| (rng.next_u64() & 0x77) as u8)
                .collect();
            push_tensor(
                entries,
                tensors,
                format!("{ep}.{proj}.weight"),
                vec![rows, packed_cols],
                &U8Dtype,
                packed_bytes,
            );

            let scale_len = usize::try_from(rows.saturating_mul(scale_cols)).unwrap_or(0);
            let scale_bytes = F8E4m3Dtype.encode_from_f32(&vec![0.5_f32; scale_len]);
            push_tensor(
                entries,
                tensors,
                format!("{ep}.{proj}.weight_scale"),
                vec![rows, scale_cols],
                &F8E4m3Dtype,
                scale_bytes,
            );

            push_tensor(
                entries,
                tensors,
                format!("{ep}.{proj}.weight_scale_2"),
                Vec::new(),
                &F32Dtype,
                0.05_f32.to_le_bytes().to_vec(),
            );
            push_tensor(
                entries,
                tensors,
                format!("{ep}.{proj}.input_scale"),
                Vec::new(),
                &F32Dtype,
                0.25_f32.to_le_bytes().to_vec(),
            );
        }
    }
}

fn push_moe(
    rng: &mut SplitMix64,
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    dims: &Qwen4ModelDimensions,
    precision: Qwen4CheckpointPrecision,
    layer_prefix: &str,
) {
    let hidden = u64::from(dims.hidden_size.get());
    let experts = u64::from(dims.routed_expert_count.get());
    let routed_inter = u64::from(dims.routed_expert_intermediate_size.get());
    let shared_inter = u64::from(dims.shared_expert_intermediate_size.get());
    let prefix = format!("{layer_prefix}.mlp");

    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.gate.weight"),
        &[experts, hidden],
        0.2,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.shared_expert.gate_proj.weight"),
        &[shared_inter, hidden],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.shared_expert.up_proj.weight"),
        &[shared_inter, hidden],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.shared_expert.down_proj.weight"),
        &[hidden, shared_inter],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.shared_expert_gate.weight"),
        &[1, hidden],
        0.1,
    );

    match precision {
        Qwen4CheckpointPrecision::Bf16Reference => {
            push_bf16_matrix(
                rng,
                entries,
                tensors,
                &format!("{prefix}.experts.gate_up_proj"),
                &[experts, routed_inter.saturating_mul(2), hidden],
                0.1,
            );
            push_bf16_matrix(
                rng,
                entries,
                tensors,
                &format!("{prefix}.experts.down_proj"),
                &[experts, hidden, routed_inter],
                0.1,
            );
        }
        Qwen4CheckpointPrecision::Nvfp4Mixed => {
            push_nvfp4_experts(rng, entries, tensors, dims, &prefix);
        }
    }
}

fn push_ple_ngram_tables(
    rng: &mut SplitMix64,
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    &Qwen4ModelDimensions {
        ple_embedding_dim,
        ple_shard_count,
        ..
    }: &Qwen4ModelDimensions,
    precision: Qwen4CheckpointPrecision,
    prefix: &str,
) {
    let ple_dim = u64::from(ple_embedding_dim.get());
    let head_dim = ple_dim
        .checked_div(PLE_NGRAM_HEAD_COUNT as u64)
        .unwrap_or(0);
    let multipliers: [i64; 3] = [3, 5, 7];
    let vocab_sizes: [i64; PLE_NGRAM_HEAD_COUNT] = [4; PLE_NGRAM_HEAD_COUNT];
    let offsets: [i64; PLE_NGRAM_HEAD_COUNT] =
        array::from_fn(|idx| i64::try_from(idx).unwrap_or(0).saturating_mul(4));

    let encode_i64 =
        |values: &[i64]| -> Vec<u8> { values.iter().flat_map(|item| item.to_le_bytes()).collect() };
    push_tensor(
        entries,
        tensors,
        format!("{prefix}.ple_embedding.layer_multipliers"),
        vec![3],
        &I64Dtype,
        encode_i64(&multipliers),
    );
    push_tensor(
        entries,
        tensors,
        format!("{prefix}.ple_embedding.ngram_heads_offsets"),
        vec![PLE_NGRAM_HEAD_COUNT as u64],
        &I64Dtype,
        encode_i64(&offsets),
    );
    push_tensor(
        entries,
        tensors,
        format!("{prefix}.ple_embedding.ngram_heads_vocab_sizes"),
        vec![PLE_NGRAM_HEAD_COUNT as u64],
        &I64Dtype,
        encode_i64(&vocab_sizes),
    );

    let total_rows = 64_u64;
    let rows_per_shard = total_rows
        .checked_div(u64::from(ple_shard_count.get()))
        .unwrap_or(0);

    if matches!(precision, Qwen4CheckpointPrecision::Nvfp4Mixed) {
        push_tensor(
            entries,
            tensors,
            format!("{prefix}.ple_embedding.ngram_embedding.weight_scale"),
            vec![1],
            &F32Dtype,
            0.25_f32.to_le_bytes().to_vec(),
        );
    }

    for shard in 0..ple_shard_count.get() {
        let name = format!("{prefix}.ple_embedding.ngram_embedding.shard_{shard}.weight");
        let count = usize::try_from(rows_per_shard.saturating_mul(head_dim)).unwrap_or(0);
        let values: Vec<f32> = (0..count).map(|_| next_small_f32(rng, 0.25)).collect();
        match precision {
            Qwen4CheckpointPrecision::Nvfp4Mixed => {
                push_tensor(
                    entries,
                    tensors,
                    name,
                    vec![rows_per_shard, head_dim],
                    &F8E4m3Dtype,
                    F8E4m3Dtype.encode_from_f32(&values),
                );
            }
            Qwen4CheckpointPrecision::Bf16Reference => {
                push_tensor(
                    entries,
                    tensors,
                    name,
                    vec![rows_per_shard, head_dim],
                    &Bf16Dtype,
                    Bf16Dtype.encode_from_f32(&values),
                );
            }
        }
    }
}

fn push_ple(
    rng: &mut SplitMix64,
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    dims: &Qwen4ModelDimensions,
    precision: Qwen4CheckpointPrecision,
    layer_prefix: &str,
) {
    let hc_w = u64::from(dims.hidden_size.get())
        .saturating_mul(u64::from(dims.hyper_connection_stream_count.get()));
    let hidden = u64::from(dims.hidden_size.get());
    let ple_dim = u64::from(dims.ple_embedding_dim.get());
    let prefix = format!("{layer_prefix}.ple");

    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.conv1d.weight"),
        &[hc_w, 1, u64::from(dims.ple_conv_kernel_size.get())],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.key_proj.weight"),
        &[hc_w, ple_dim],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.value_proj.weight"),
        &[hidden, ple_dim],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.norm_conv.weight"),
        &[hc_w],
        0.05,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.norm_key.weight"),
        &[hc_w],
        0.05,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        &format!("{prefix}.norm_query.weight"),
        &[hc_w],
        0.05,
    );
    push_ple_ngram_tables(rng, entries, tensors, dims, precision, &prefix);
}

fn push_global_tensors(
    rng: &mut SplitMix64,
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    dimensions: &Qwen4ModelDimensions,
) {
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        "model.language_model.embed_tokens.weight",
        &[
            u64::from(dimensions.vocabulary_size.get()),
            u64::from(dimensions.hidden_size.get()),
        ],
        0.25,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        "lm_head.weight",
        &[
            u64::from(dimensions.vocabulary_size.get()),
            u64::from(dimensions.hidden_size.get()),
        ],
        0.25,
    );
    push_hc_mix(
        rng,
        entries,
        tensors,
        dimensions,
        "model.language_model.hyper_connection_mixer",
    );
}

fn push_mtp_tensors(
    rng: &mut SplitMix64,
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    dimensions: &Qwen4ModelDimensions,
) {
    let hidden = u64::from(dimensions.hidden_size.get());
    let hyper_width = u64::from(dimensions.hyper_width());
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        "mtp.fc_embedding.weight",
        &[hidden, hidden],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        "mtp.fc_hidden.weight",
        &[hidden, hidden],
        0.1,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        "mtp.pre_fc_norm_embedding.weight",
        &[hidden],
        0.05,
    );
    push_bf16_matrix(
        rng,
        entries,
        tensors,
        "mtp.pre_fc_norm_hidden.weight",
        &[hyper_width],
        0.05,
    );
    push_hc_mix(
        rng,
        entries,
        tensors,
        dimensions,
        "mtp.hyper_connection_mixer",
    );
    push_hc(
        rng,
        entries,
        tensors,
        dimensions,
        "mtp.layers.0.attn_hyper_connection",
    );
    push_hc(
        rng,
        entries,
        tensors,
        dimensions,
        "mtp.layers.0.mlp_hyper_connection",
    );
    push_qsa(rng, entries, tensors, dimensions, "mtp.layers.0");
    push_moe(
        rng,
        entries,
        tensors,
        dimensions,
        Qwen4CheckpointPrecision::Bf16Reference,
        "mtp.layers.0",
    );
}

fn push_layer_tensors(
    rng: &mut SplitMix64,
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    dimensions: &Qwen4ModelDimensions,
    precision: Qwen4CheckpointPrecision,
) {
    for layer_index in 0..dimensions.layer_count.get() {
        let prefix = format!("model.language_model.layers.{layer_index}");
        push_hc(
            rng,
            entries,
            tensors,
            dimensions,
            &format!("{prefix}.attn_hyper_connection"),
        );
        push_hc(
            rng,
            entries,
            tensors,
            dimensions,
            &format!("{prefix}.mlp_hyper_connection"),
        );

        match Qwen4LayerKind::at_layer_index(layer_index as usize) {
            Qwen4LayerKind::LinearAttention => {
                push_gdn(rng, entries, tensors, dimensions, &prefix);
            }
            Qwen4LayerKind::SparseFullAttention => {
                push_qsa(rng, entries, tensors, dimensions, &prefix);
            }
        }

        push_moe(rng, entries, tensors, dimensions, precision, &prefix);

        if layer_index == dimensions.ple_layer_index {
            push_ple(rng, entries, tensors, dimensions, precision, &prefix);
        }
    }
}

fn apply_mutation(
    entries: &mut Vec<TensorSchemaEntry>,
    tensors: &mut Vec<NamedTensorBytes>,
    mutation: &SyntheticTensorMutation,
) {
    match mutation {
        SyntheticTensorMutation::FillBf16Nan { name } => {
            if let Some(NamedTensorBytes { bytes, .. }) = tensors
                .iter_mut()
                .find(|NamedTensorBytes { name: item, .. }| item == *name)
            {
                let (chunks, _) = bytes.as_chunks_mut::<2>();
                for chunk in chunks {
                    *chunk = 0x7FC0_u16.to_le_bytes();
                }
            }
        }
        SyntheticTensorMutation::Remove { name } => {
            entries.retain(|TensorSchemaEntry { name: item, .. }| item != *name);
            tensors.retain(|NamedTensorBytes { name: item, .. }| item != *name);
        }
        SyntheticTensorMutation::Replace {
            name,
            shape,
            dtype,
            bytes,
        } => {
            entries.retain(|TensorSchemaEntry { name: item, .. }| item != *name);
            tensors.retain(|NamedTensorBytes { name: item, .. }| item != *name);
            entries.push(TensorSchemaEntry::new(
                (*name).to_owned(),
                shape.clone(),
                *dtype,
            ));
            tensors.push(NamedTensorBytes {
                name: (*name).to_owned(),
                bytes: bytes.clone(),
            });
        }
        SyntheticTensorMutation::TruncateTensorAfterValidation { name } => {
            if let Some(entry_pos) = entries
                .iter()
                .position(|TensorSchemaEntry { name: item, .. }| item == *name)
                && let Some(tail) = entries.get_mut(entry_pos..)
            {
                tail.rotate_left(1);
            }
            if let Some(tensor_pos) = tensors
                .iter()
                .position(|NamedTensorBytes { name: item, .. }| item == *name)
                && let Some(tail) = tensors.get_mut(tensor_pos..)
            {
                tail.rotate_left(1);
            }
        }
    }
}

struct NamedTensorBytes {
    name: String,
    bytes: Vec<u8>,
}

/// On-disk synthetic Qwen4 safetensors checkpoint kept alive for the duration of a test.
pub struct SyntheticQwen4Checkpoint {
    _directory: TempDir,
    pub shard_path: PathBuf,
    pub tensor_schemas: ConsumedAndIgnoredTensorSchemas,
    pub checkpoint: ValidatedSafetensorsCheckpoint,
}

impl SyntheticQwen4Checkpoint {
    /// Writes and validates a deterministic synthetic Qwen4 checkpoint in `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendTestError`] if temporary shard creation, writing, or validation fails.
    pub fn build(
        dimensions: &Qwen4ModelDimensions,
        precision: Qwen4CheckpointPrecision,
        seed: u64,
    ) -> Result<Self, Qwen4CudaBackendTestError> {
        Self::build_with_mutation(dimensions, precision, seed, None)
    }

    /// Writes and validates a synthetic Qwen4 checkpoint with an optional targeted defect for error-path tests.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4CudaBackendTestError`] if temporary shard creation, writing, or validation fails.
    pub fn build_with_mutation(
        dimensions: &Qwen4ModelDimensions,
        precision: Qwen4CheckpointPrecision,
        seed: u64,
        mutation: Option<&SyntheticTensorMutation>,
    ) -> Result<Self, Qwen4CudaBackendTestError> {
        let mut rng = SplitMix64::new(seed);
        let mut entries = Vec::new();
        let mut tensors = Vec::new();

        push_global_tensors(&mut rng, &mut entries, &mut tensors, dimensions);
        push_layer_tensors(&mut rng, &mut entries, &mut tensors, dimensions, precision);
        push_mtp_tensors(&mut rng, &mut entries, &mut tensors, dimensions);
        if let Some(target_mutation) = mutation {
            apply_mutation(&mut entries, &mut tensors, target_mutation);
        }

        let directory = tempfile::tempdir().map_err(Qwen4CudaBackendTestError::TempDir)?;
        let shard_path = directory.path().join("model.safetensors");
        let mut shard_writer = SafetensorsShardWriter::create(&shard_path, &entries)
            .map_err(Qwen4CudaBackendTestError::ShardWriter)?;
        for NamedTensorBytes { name, bytes } in tensors {
            shard_writer
                .write_tensor(&name, &bytes)
                .map_err(Qwen4CudaBackendTestError::ShardWriter)?;
        }
        shard_writer
            .finish()
            .map_err(Qwen4CudaBackendTestError::ShardWriter)?;

        let schemas = ConsumedAndIgnoredTensorSchemas {
            consumed: TensorSchema { entries },
            ignored: TensorSchema {
                entries: Vec::new(),
            },
        };
        let checkpoint = ValidatedSafetensorsCheckpoint::read_headers_and_validate(
            &schemas,
            slice::from_ref(&shard_path),
        )
        .map_err(Qwen4CudaBackendTestError::Checkpoint)?;

        if matches!(
            mutation,
            Some(SyntheticTensorMutation::TruncateTensorAfterValidation { .. })
        ) {
            OpenOptions::new()
                .write(true)
                .open(&shard_path)
                .and_then(|file| {
                    let current_len = file.metadata()?.len();
                    file.set_len(current_len.saturating_sub(1))
                })
                .map_err(Qwen4CudaBackendTestError::TempDir)?;
        }

        Ok(Self {
            _directory: directory,
            shard_path,
            tensor_schemas: schemas,
            checkpoint,
        })
    }
}
