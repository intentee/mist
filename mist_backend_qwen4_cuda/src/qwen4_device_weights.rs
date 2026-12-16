use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::thread;

use mist_cuda_activation_quantization_kernels::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_mapped_pinned_host_allocation::CudaMappedPinnedHostAllocation;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_nvfp4_activation_quantization::nvfp4_token_row::Nvfp4TokenRow;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_qwen4_checkpoint_schema::qwen4_layer_kind::Qwen4LayerKind;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_serving_capacity_plan::embedding_placement::EmbeddingPlacement;
use mist_serving_capacity_plan::weight_compression::WeightCompression;

use crate::arena_builder::ArenaBuilder;
use crate::arena_carver::ArenaCarver;
use crate::arena_slice_plan::ArenaSlicePlan;
use crate::attention_layer_weights::AttentionLayerWeights;
use crate::decoder_layer_weights::DecoderLayerWeights;
use crate::dfloat11_device_matrix::Dfloat11DeviceMatrix;
use crate::dfloat11_lm_head_slice::Dfloat11LmHeadSlice;
use crate::dfloat11_weight_uploader::Dfloat11WeightUploader;
use crate::gdn_layer_weights::GdnLayerWeights;
use crate::hyper_connection_mix_weights::HyperConnectionMixWeights;
use crate::hyper_connection_weights::HyperConnectionWeights;
use crate::lm_head_slice_range::LmHeadSliceRange;
use crate::lm_head_weight::LmHeadWeight;
use crate::moe_layer_weights::MoeLayerWeights;
use crate::mtp_layer_weights::MtpLayerWeights;
use crate::mtp_qsa_layer_weights::MtpQsaLayerWeights;
use crate::nvfp4_dense_weight::Nvfp4DenseWeight;
use crate::ple_layer_weights::PleLayerWeights;
use crate::qsa_layer_weights::QsaLayerWeights;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::qwen4_model_dimensions::Qwen4ModelDimensions;
use crate::resolved_dfloat11_upload::ResolvedDfloat11Upload;
use crate::routed_expert_weights::RoutedExpertWeights;
use crate::static_bf16_matrix::StaticBf16Matrix;

fn plan_hyper_mix(
    builder: &mut ArenaBuilder,
    dimensions: &Qwen4ModelDimensions,
) -> PlannedHyperMix {
    let hc_width = dimensions.hyper_width();
    let low_rank = dimensions.hyper_connection_low_rank.get();
    PlannedHyperMix {
        hc_norm: builder.reserve_elements(&[hc_width], size_of::<u16>()),
        input_mix_down: builder.reserve_elements(&[low_rank, hc_width], size_of::<u16>()),
        input_mix_up: builder.reserve_elements(&[hc_width, low_rank], size_of::<u16>()),
    }
}

fn plan_hyper(builder: &mut ArenaBuilder, dimensions: &Qwen4ModelDimensions) -> PlannedHyper {
    let mix = plan_hyper_mix(builder, dimensions);
    let block_inject = builder.reserve_elements(
        &[
            dimensions.hyper_connection_stream_count.get(),
            dimensions.hyper_width(),
        ],
        size_of::<u16>(),
    );
    PlannedHyper { mix, block_inject }
}

fn plan_bf16_matrix(
    builder: &mut ArenaBuilder,
    extents: &[u32],
    compress: bool,
) -> PlannedBf16Matrix {
    if compress {
        let byte_count = extents.iter().fold(size_of::<u16>(), |acc, &extent| {
            acc.saturating_mul(extent as usize)
        });
        PlannedBf16Matrix::Dfloat11 {
            expected_bytes: byte_count,
        }
    } else {
        PlannedBf16Matrix::Uncompressed(builder.reserve_elements(extents, size_of::<u16>()))
    }
}

fn plan_gdn(
    builder: &mut ArenaBuilder,
    dimensions: &Qwen4ModelDimensions,
    compress: bool,
) -> PlannedGdn {
    let hidden = dimensions.hidden_size.get();
    let qkv = dimensions.gdn_qkv_width();
    let value_width = dimensions.gdn_value_width();
    let value_heads = dimensions.linear_attention_value_head_count.get();
    let value_dim = dimensions.linear_attention_value_head_dim.get();
    let conv_k = dimensions.linear_attention_conv_kernel_size.get();
    let in_proj_rows = qkv
        .saturating_add(value_width)
        .saturating_add(value_heads.saturating_mul(2));

    PlannedGdn {
        decay_rates_f64: builder.reserve_elements(&[value_heads], size_of::<f64>()),
        dt_biases_f64: builder.reserve_elements(&[value_heads], size_of::<f64>()),
        conv1d_f32: builder.reserve_elements(&[qkv, conv_k], size_of::<f32>()),
        in_proj_qkv_gate_decay_beta: plan_bf16_matrix(builder, &[in_proj_rows, hidden], compress),
        norm_f32: builder.reserve_elements(&[value_dim], size_of::<f32>()),
        out_proj: plan_bf16_matrix(builder, &[hidden, value_width], compress),
    }
}

fn plan_qsa(
    builder: &mut ArenaBuilder,
    dimensions: &Qwen4ModelDimensions,
    compress: bool,
) -> PlannedQsa {
    let hidden = dimensions.hidden_size.get();
    let q_width = dimensions.qsa_query_width();
    let kv_width = dimensions.qsa_kv_width();
    let head_dim = dimensions.full_attention_head_dim.get();
    let idx_qk_width = dimensions.qsa_indexer_qk_width();
    let idx_dim = dimensions.indexer_head_dim.get();
    let in_proj_rows = q_width
        .saturating_mul(2)
        .saturating_add(kv_width.saturating_mul(2))
        .saturating_add(idx_qk_width);

    PlannedQsa {
        in_proj_qkv_indexer: plan_bf16_matrix(builder, &[in_proj_rows, hidden], compress),
        o_proj: plan_bf16_matrix(builder, &[hidden, q_width], compress),
        q_norm: builder.reserve_elements(&[head_dim], size_of::<u16>()),
        k_norm: builder.reserve_elements(&[head_dim], size_of::<u16>()),
        indexer_q_norm: builder.reserve_elements(&[idx_dim], size_of::<u16>()),
        indexer_k_norm: builder.reserve_elements(&[idx_dim], size_of::<u16>()),
    }
}

fn plan_mtp_qsa(builder: &mut ArenaBuilder, dimensions: &Qwen4ModelDimensions) -> PlannedMtpQsa {
    let hidden = dimensions.hidden_size.get();
    let q_width = dimensions.qsa_query_width();
    let kv_width = dimensions.qsa_kv_width();
    let head_dim = dimensions.full_attention_head_dim.get();
    let in_proj_rows = q_width
        .saturating_mul(2)
        .saturating_add(kv_width.saturating_mul(2));

    PlannedMtpQsa {
        in_proj_qkv: builder.reserve_elements(&[in_proj_rows, hidden], size_of::<u16>()),
        o_proj: builder.reserve_elements(&[hidden, q_width], size_of::<u16>()),
        q_norm: builder.reserve_elements(&[head_dim], size_of::<u16>()),
        k_norm: builder.reserve_elements(&[head_dim], size_of::<u16>()),
    }
}

fn plan_ple(
    builder: &mut ArenaBuilder,
    dimensions: &Qwen4ModelDimensions,
    compress: bool,
) -> PlannedPle {
    let hc_width = dimensions.hyper_width();
    let ple_dim = dimensions.ple_embedding_dim.get();
    let hidden = dimensions.hidden_size.get();
    let conv_k = dimensions.ple_conv_kernel_size.get();
    let kv_rows = hc_width.saturating_add(hidden);

    PlannedPle {
        conv1d: builder.reserve_elements(&[hc_width, conv_k], size_of::<u16>()),
        key_value_proj: plan_bf16_matrix(builder, &[kv_rows, ple_dim], compress),
        norm_conv: builder.reserve_elements(&[hc_width], size_of::<u16>()),
        norm_key: builder.reserve_elements(&[hc_width], size_of::<u16>()),
        norm_query: builder.reserve_elements(&[hc_width], size_of::<u16>()),
    }
}

fn plan_moe(
    builder: &mut ArenaBuilder,
    &Qwen4ModelDimensions {
        hidden_size,
        routed_expert_count,
        routed_expert_intermediate_size,
        shared_expert_intermediate_size,
        ..
    }: &Qwen4ModelDimensions,
    precision: Qwen4CheckpointPrecision,
    compress: bool,
) -> Result<PlannedMoe, Qwen4CudaBackendError> {
    let hidden = hidden_size.get();
    let experts = routed_expert_count.get();
    let routed_inter = routed_expert_intermediate_size.get();
    let shared_inter = shared_expert_intermediate_size.get();

    let router_and_shared_rows = experts.saturating_add(shared_inter.saturating_mul(2));
    let router_and_shared_gate_up_proj =
        plan_bf16_matrix(builder, &[router_and_shared_rows, hidden], compress);
    let shared_expert_down_proj = plan_bf16_matrix(builder, &[hidden, shared_inter], compress);
    let shared_expert_gate = builder.reserve_elements(&[1, hidden], size_of::<u16>());

    let routed_res = match precision {
        Qwen4CheckpointPrecision::Nvfp4Mixed => Nvfp4RowBytes::of_input_columns(hidden_size)
            .zip(Nvfp4RowBytes::of_input_columns(
                routed_expert_intermediate_size,
            ))
            .zip(routed_inter.checked_mul(2))
            .ok_or(Qwen4CudaBackendError::InvalidConfiguration {
                reason: "MoE dimensions violate NVFP4 row alignment",
            })
            .map(|((hidden_row, inter_row), two_inter)| {
                PlannedRouted::Nvfp4(PlannedNvfp4Routed {
                    gate_up_packed: builder.reserve_elements(
                        &[experts, two_inter, hidden_row.packed_byte_count().get()],
                        size_of::<u8>(),
                    ),
                    gate_up_block_scales: builder.reserve_elements(
                        &[
                            experts,
                            two_inter,
                            hidden_row.block_scale_byte_count().get(),
                        ],
                        size_of::<u8>(),
                    ),
                    gate_up_shared_input_global_scale: builder
                        .reserve(size_of::<Nvfp4InputGlobalScale>()),
                    gate_up_accumulator_scales: builder
                        .reserve_elements(&[experts, 2], size_of::<f32>()),
                    down_packed: builder.reserve_elements(
                        &[experts, hidden, inter_row.packed_byte_count().get()],
                        size_of::<u8>(),
                    ),
                    down_block_scales: builder.reserve_elements(
                        &[experts, hidden, inter_row.block_scale_byte_count().get()],
                        size_of::<u8>(),
                    ),
                    down_input_global_scales: builder
                        .reserve_elements(&[experts], size_of::<Nvfp4InputGlobalScale>()),
                    down_accumulator_scales: builder.reserve_elements(&[experts], size_of::<f32>()),
                })
            }),
        Qwen4CheckpointPrecision::Bf16Reference => routed_inter
            .checked_mul(2)
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .map(|two_inter| PlannedRouted::Bf16 {
                gate_up_proj: builder
                    .reserve_elements(&[experts, two_inter, hidden], size_of::<u16>()),
                down_proj: builder
                    .reserve_elements(&[experts, hidden, routed_inter], size_of::<u16>()),
            }),
    };

    routed_res.map(|routed| PlannedMoe {
        router_and_shared_gate_up_proj,
        shared_expert_down_proj,
        shared_expert_gate,
        routed,
    })
}

fn plan_mtp(
    builder: &mut ArenaBuilder,
    dimensions: &Qwen4ModelDimensions,
    precision: Qwen4CheckpointPrecision,
) -> Result<PlannedMtp, Qwen4CudaBackendError> {
    let hidden = dimensions.hidden_size.get();
    let hc_width = dimensions.hyper_width();
    let pre_fc_norm_embedding = builder.reserve_elements(&[hidden], size_of::<u16>());
    let pre_fc_norm_hidden = builder.reserve_elements(&[hc_width], size_of::<u16>());
    let fc_embedding = builder.reserve_elements(&[hidden, hidden], size_of::<u16>());
    let fc_hidden = builder.reserve_elements(&[hidden, hidden], size_of::<u16>());
    let attn_hc = plan_hyper(builder, dimensions);
    let qsa = plan_mtp_qsa(builder, dimensions);
    let mlp_hc = plan_hyper(builder, dimensions);
    plan_moe(builder, dimensions, precision, false).map(|moe| {
        let final_hc_mixer = plan_hyper_mix(builder, dimensions);
        PlannedMtp {
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            attn_hc,
            qsa,
            mlp_hc,
            moe,
            final_hc_mixer,
        }
    })
}

fn plan_weights(
    dimensions: &Qwen4ModelDimensions,
    precision: Qwen4CheckpointPrecision,
    embedding_placement: EmbeddingPlacement,
    weight_compression: WeightCompression,
) -> Result<PlannedWeights, Qwen4CudaBackendError> {
    let mut builder = ArenaBuilder::default();
    let vocab = dimensions.vocabulary_size.get();
    let hidden = dimensions.hidden_size.get();
    let compress = weight_compression == WeightCompression::Dfloat11StaticBf16;

    let embed_tokens = match embedding_placement {
        EmbeddingPlacement::Device => {
            Some(builder.reserve_elements(&[vocab, hidden], size_of::<u16>()))
        }
        EmbeddingPlacement::MappedPinnedHost => None,
    };
    let lm_head = plan_bf16_matrix(&mut builder, &[vocab, hidden], compress);
    let mtp_draft_lm_head = (precision == Qwen4CheckpointPrecision::Nvfp4Mixed)
        .then(|| {
            Nvfp4RowBytes::of_input_columns(dimensions.hidden_size).map(|row_bytes| {
                PlannedNvfp4DenseWeight {
                    packed_rows: builder.reserve_elements(
                        &[vocab, row_bytes.packed_byte_count().get()],
                        size_of::<u8>(),
                    ),
                    block_scale_rows: builder.reserve_elements(
                        &[vocab, row_bytes.block_scale_byte_count().get()],
                        size_of::<u8>(),
                    ),
                    input_global_scale: builder.reserve(size_of::<Nvfp4InputGlobalScale>()),
                    accumulator_scale: builder.reserve(size_of::<f32>()),
                    row_bytes,
                }
            })
        })
        .flatten();
    let final_hc_mixer = plan_hyper_mix(&mut builder, dimensions);
    let rotary_inv_freq_f32 = builder.reserve_elements(
        &[dimensions.full_attention_rotary_dim.get() / 2],
        size_of::<f32>(),
    );

    let mut gdn_layer_index = 0_usize;
    let mut qsa_layer_index = 0_usize;

    (0..dimensions.layer_count.get())
        .map(|layer_index| {
            let attn_hc = plan_hyper(&mut builder, dimensions);
            let attention = match Qwen4LayerKind::at_layer_index(layer_index as usize) {
                Qwen4LayerKind::LinearAttention => {
                    let plan = plan_gdn(&mut builder, dimensions, compress);
                    let idx = gdn_layer_index;
                    gdn_layer_index = gdn_layer_index.saturating_add(1);
                    PlannedAttention::Gdn {
                        gdn_layer_index: idx,
                        plan,
                    }
                }
                Qwen4LayerKind::SparseFullAttention => {
                    let plan = plan_qsa(&mut builder, dimensions, compress);
                    let idx = qsa_layer_index;
                    qsa_layer_index = qsa_layer_index.saturating_add(1);
                    PlannedAttention::Qsa {
                        qsa_layer_index: idx,
                        plan,
                    }
                }
            };
            let mlp_hc = plan_hyper(&mut builder, dimensions);
            plan_moe(&mut builder, dimensions, precision, compress).map(|moe| {
                let ple = (layer_index == dimensions.ple_layer_index)
                    .then(|| plan_ple(&mut builder, dimensions, compress));
                PlannedLayer {
                    attn_hc,
                    attention,
                    mlp_hc,
                    moe,
                    ple,
                }
            })
        })
        .collect::<Result<Vec<PlannedLayer>, Qwen4CudaBackendError>>()
        .and_then(|layers| {
            plan_mtp(&mut builder, dimensions, precision).and_then(|mtp| {
                builder.total_bytes().map(|total_bytes| PlannedWeights {
                    total_bytes,
                    embed_tokens,
                    lm_head,
                    mtp_draft_lm_head,
                    final_hc_mixer,
                    rotary_inv_freq_f32,
                    layers,
                    mtp,
                })
            })
        })
}

fn read_tensor_bytes(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    name: &str,
) -> Result<Vec<u8>, Qwen4CudaBackendError> {
    checkpoint
        .tensor(name)
        .and_then(LocatedTensor::read_bytes)
        .map_err(|source| Qwen4CudaBackendError::CheckpointTensorUnreadable {
            name: name.to_owned(),
            source: Box::new(source),
        })
}

fn decode_bf16_values(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    name: &str,
) -> Result<Vec<f32>, Qwen4CudaBackendError> {
    read_tensor_bytes(checkpoint, name).and_then(|raw| {
        let (chunks, remainder) = raw.as_chunks::<2>();
        remainder
            .is_empty()
            .then(|| {
                chunks
                    .iter()
                    .map(|&bits| Bf16Dtype::value_of_bits(u16::from_le_bytes(bits)))
                    .collect()
            })
            .ok_or_else(|| Qwen4CudaBackendError::CheckpointTensorInvalid {
                name: name.to_owned(),
                reason: "BF16 tensor byte length is odd",
            })
    })
}

fn read_positive_f32_scalar(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    name: &str,
) -> Result<f32, Qwen4CudaBackendError> {
    read_tensor_bytes(checkpoint, name).and_then(|bytes| {
        <[u8; 4]>::try_from(bytes)
            .ok()
            .map(f32::from_le_bytes)
            .filter(|&value| value.is_finite() && value > 0.0)
            .ok_or_else(|| Qwen4CudaBackendError::CheckpointTensorInvalid {
                name: name.to_owned(),
                reason: "F32 scalar scale must be 4 bytes, finite, and positive",
            })
    })
}

fn encode_input_global_scale_bytes(input_scale: f32) -> [u8; 8] {
    let scale = Nvfp4InputGlobalScale {
        global_scale: 1.0 / input_scale,
        reciprocal_global_scale: input_scale,
    };
    let global = scale.global_scale.to_le_bytes();
    let reciprocal = scale.reciprocal_global_scale.to_le_bytes();
    [
        global[0],
        global[1],
        global[2],
        global[3],
        reciprocal[0],
        reciprocal[1],
        reciprocal[2],
        reciprocal[3],
    ]
}

fn upload_hyper_mix(
    uploader: &mut WeightUploader<'_>,
    &PlannedHyperMix {
        hc_norm,
        input_mix_down,
        input_mix_up,
    }: &PlannedHyperMix,
    prefix: &str,
) -> HyperConnectionMixWeights {
    HyperConnectionMixWeights {
        hc_norm: uploader.upload_raw(hc_norm, &format!("{prefix}.hc_norm.weight")),
        input_mix_down: uploader.upload_raw(
            input_mix_down,
            &format!("{prefix}.input_mix_weight_down.weight"),
        ),
        input_mix_up: uploader.upload_raw(
            input_mix_up,
            &format!("{prefix}.input_mix_weight_up.weight"),
        ),
    }
}

fn upload_hyper(
    uploader: &mut WeightUploader<'_>,
    PlannedHyper { mix, block_inject }: &PlannedHyper,
    prefix: &str,
) -> HyperConnectionWeights {
    HyperConnectionWeights {
        mix: upload_hyper_mix(uploader, mix, prefix),
        block_inject: uploader.upload_raw(
            *block_inject,
            &format!("{prefix}.block_inject_weight.weight"),
        ),
    }
}

fn read_checked_concatenated_bytes(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    names: &[&str],
    expected_bytes: usize,
) -> Result<Vec<u8>, Qwen4CudaBackendError> {
    let first_name = names.first().copied().unwrap_or_default();
    names
        .iter()
        .try_fold(Vec::with_capacity(expected_bytes), |mut combined, &name| {
            read_tensor_bytes(checkpoint, name).map(|bytes| {
                combined.extend_from_slice(&bytes);
                combined
            })
        })
        .and_then(|combined| {
            (combined.len() == expected_bytes)
                .then_some(combined)
                .ok_or_else(|| Qwen4CudaBackendError::CheckpointTensorInvalid {
                    name: first_name.to_owned(),
                    reason: "tensor byte count does not match planned weight region",
                })
        })
}

fn upload_bf16_matrix_concatenated(
    uploader: &mut WeightUploader<'_>,
    LayerDfloat11Batch {
        base_index,
        raw_matrices,
    }: &mut LayerDfloat11Batch,
    plan: PlannedBf16Matrix,
    names: &[&str],
) -> PendingStaticBf16 {
    match plan {
        PlannedBf16Matrix::Uncompressed(slice_plan) => {
            PendingStaticBf16::Uncompressed(uploader.upload_concatenated_raw(slice_plan, names))
        }
        PlannedBf16Matrix::Dfloat11 { expected_bytes } => {
            match read_checked_concatenated_bytes(uploader.checkpoint, names, expected_bytes) {
                Ok(bytes) => {
                    let global_index = base_index.saturating_add(raw_matrices.len());
                    raw_matrices.push(bytes);
                    PendingStaticBf16::Dfloat11(global_index)
                }
                Err(error) => {
                    let fallback = uploader.record_error(error);
                    PendingStaticBf16::Uncompressed(fallback)
                }
            }
        }
    }
}

fn upload_bf16_matrix_raw(
    uploader: &mut WeightUploader<'_>,
    dfloat11_batch: &mut LayerDfloat11Batch,
    plan: PlannedBf16Matrix,
    name: &str,
) -> PendingStaticBf16 {
    upload_bf16_matrix_concatenated(uploader, dfloat11_batch, plan, &[name])
}

fn resolve_static_bf16_matrix(
    pending: PendingStaticBf16,
    matrices: &[Dfloat11DeviceMatrix],
) -> Result<StaticBf16Matrix, Qwen4CudaBackendError> {
    match pending {
        PendingStaticBf16::Uncompressed(region) => Ok(StaticBf16Matrix::Uncompressed(region)),
        PendingStaticBf16::Dfloat11(idx) => matrices
            .get(idx)
            .copied()
            .map(StaticBf16Matrix::Dfloat11)
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow),
    }
}

fn upload_gdn(
    uploader: &mut WeightUploader<'_>,
    dfloat11_batch: &mut LayerDfloat11Batch,
    &PlannedGdn {
        decay_rates_f64,
        dt_biases_f64,
        conv1d_f32,
        in_proj_qkv_gate_decay_beta,
        norm_f32,
        out_proj,
    }: &PlannedGdn,
    layer_prefix: &str,
) -> PendingGdnWeights {
    let prefix = format!("{layer_prefix}.linear_attn");
    let qkv_name = format!("{prefix}.in_proj_qkv.weight");
    let z_name = format!("{prefix}.in_proj_z.weight");
    let a_name = format!("{prefix}.in_proj_a.weight");
    let b_name = format!("{prefix}.in_proj_b.weight");
    PendingGdnWeights {
        decay_rates_f64: uploader.upload_bf16_to_f64(
            decay_rates_f64,
            &format!("{prefix}.A_log"),
            f64::exp,
        ),
        dt_biases_f64: uploader.upload_bf16_to_f64(
            dt_biases_f64,
            &format!("{prefix}.dt_bias"),
            |value| value,
        ),
        conv1d_f32: uploader.upload_bf16_to_f32(conv1d_f32, &format!("{prefix}.conv1d.weight")),
        in_proj_qkv_gate_decay_beta: upload_bf16_matrix_concatenated(
            uploader,
            dfloat11_batch,
            in_proj_qkv_gate_decay_beta,
            &[&qkv_name, &z_name, &a_name, &b_name],
        ),
        norm_f32: uploader.upload_bf16_to_f32(norm_f32, &format!("{prefix}.norm.weight")),
        out_proj: upload_bf16_matrix_raw(
            uploader,
            dfloat11_batch,
            out_proj,
            &format!("{prefix}.out_proj.weight"),
        ),
    }
}

fn upload_qsa(
    uploader: &mut WeightUploader<'_>,
    dfloat11_batch: &mut LayerDfloat11Batch,
    &PlannedQsa {
        in_proj_qkv_indexer,
        o_proj,
        q_norm,
        k_norm,
        indexer_q_norm,
        indexer_k_norm,
    }: &PlannedQsa,
    layer_prefix: &str,
) -> PendingQsaWeights {
    let prefix = format!("{layer_prefix}.self_attn");
    let q_name = format!("{prefix}.q_proj.weight");
    let k_name = format!("{prefix}.k_proj.weight");
    let v_name = format!("{prefix}.v_proj.weight");
    let idx_name = format!("{prefix}.indexer.index_qk_proj.weight");
    PendingQsaWeights {
        in_proj_qkv_indexer: upload_bf16_matrix_concatenated(
            uploader,
            dfloat11_batch,
            in_proj_qkv_indexer,
            &[&q_name, &k_name, &v_name, &idx_name],
        ),
        o_proj: upload_bf16_matrix_raw(
            uploader,
            dfloat11_batch,
            o_proj,
            &format!("{prefix}.o_proj.weight"),
        ),
        q_norm: uploader.upload_raw(q_norm, &format!("{prefix}.q_norm.weight")),
        k_norm: uploader.upload_raw(k_norm, &format!("{prefix}.k_norm.weight")),
        indexer_q_norm: uploader.upload_raw(
            indexer_q_norm,
            &format!("{prefix}.indexer.q_layernorm.weight"),
        ),
        indexer_k_norm: uploader.upload_raw(
            indexer_k_norm,
            &format!("{prefix}.indexer.k_layernorm.weight"),
        ),
    }
}

fn upload_mtp_qsa(
    uploader: &mut WeightUploader<'_>,
    &PlannedMtpQsa {
        in_proj_qkv,
        o_proj,
        q_norm,
        k_norm,
    }: &PlannedMtpQsa,
    layer_prefix: &str,
) -> MtpQsaLayerWeights {
    let prefix = format!("{layer_prefix}.self_attn");
    let q_name = format!("{prefix}.q_proj.weight");
    let k_name = format!("{prefix}.k_proj.weight");
    let v_name = format!("{prefix}.v_proj.weight");
    MtpQsaLayerWeights {
        in_proj_qkv: uploader.upload_concatenated_raw(in_proj_qkv, &[&q_name, &k_name, &v_name]),
        o_proj: uploader.upload_raw(o_proj, &format!("{prefix}.o_proj.weight")),
        q_norm: uploader.upload_raw(q_norm, &format!("{prefix}.q_norm.weight")),
        k_norm: uploader.upload_raw(k_norm, &format!("{prefix}.k_norm.weight")),
    }
}

fn upload_ple(
    uploader: &mut WeightUploader<'_>,
    dfloat11_batch: &mut LayerDfloat11Batch,
    &PlannedPle {
        conv1d,
        key_value_proj,
        norm_conv,
        norm_key,
        norm_query,
    }: &PlannedPle,
    layer_prefix: &str,
) -> PendingPleWeights {
    let prefix = format!("{layer_prefix}.ple");
    let key_name = format!("{prefix}.key_proj.weight");
    let value_name = format!("{prefix}.value_proj.weight");
    PendingPleWeights {
        conv1d: uploader.upload_raw(conv1d, &format!("{prefix}.conv1d.weight")),
        key_value_proj: upload_bf16_matrix_concatenated(
            uploader,
            dfloat11_batch,
            key_value_proj,
            &[&key_name, &value_name],
        ),
        norm_conv: uploader.upload_raw(norm_conv, &format!("{prefix}.norm_conv.weight")),
        norm_key: uploader.upload_raw(norm_key, &format!("{prefix}.norm_key.weight")),
        norm_query: uploader.upload_raw(norm_query, &format!("{prefix}.norm_query.weight")),
    }
}

fn read_one_nvfp4_expert_scales(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    expert_prefix: &str,
) -> Result<Nvfp4ExpertScaleSummary, Qwen4CudaBackendError> {
    read_positive_f32_scalar(
        checkpoint,
        &format!("{expert_prefix}.gate_proj.input_scale"),
    )
    .and_then(|gate_in| {
        read_positive_f32_scalar(checkpoint, &format!("{expert_prefix}.up_proj.input_scale"))
            .and_then(|up_in| {
                read_positive_f32_scalar(
                    checkpoint,
                    &format!("{expert_prefix}.gate_proj.weight_scale_2"),
                )
                .and_then(|gate_w2_scale| {
                    read_positive_f32_scalar(
                        checkpoint,
                        &format!("{expert_prefix}.up_proj.weight_scale_2"),
                    )
                    .and_then(|up_w2_scale| {
                        read_positive_f32_scalar(
                            checkpoint,
                            &format!("{expert_prefix}.down_proj.input_scale"),
                        )
                        .and_then(|down_in| {
                            read_positive_f32_scalar(
                                checkpoint,
                                &format!("{expert_prefix}.down_proj.weight_scale_2"),
                            )
                            .map(|down_w2| Nvfp4ExpertScaleSummary {
                                shared_gate_up_input_scale: gate_in.max(up_in),
                                gate_w2_scale,
                                up_w2_scale,
                                down_input_scale_bytes: encode_input_global_scale_bytes(down_in),
                                down_acc_scale_bytes: (down_in * down_w2).to_le_bytes(),
                            })
                        })
                    })
                })
            })
    })
}

fn read_tensor_exact_into(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    name: &str,
    destination: &mut [u8],
) -> Result<(), Qwen4CudaBackendError> {
    checkpoint
        .tensor(name)
        .and_then(|tensor| tensor.read_exact_into(destination))
        .map_err(|source| Qwen4CudaBackendError::CheckpointTensorUnreadable {
            name: name.to_owned(),
            source: Box::new(source),
        })
}

fn stage_one_nvfp4_expert(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    Nvfp4ExpertStagingSlices {
        gate_up_packed,
        gate_up_block_scales,
        down_packed,
        down_block_scales,
    }: Nvfp4ExpertStagingSlices<'_>,
    mlp_prefix: &str,
    expert_index: usize,
) -> Result<Nvfp4ExpertScaleSummary, Qwen4CudaBackendError> {
    let expert_prefix = format!("{mlp_prefix}.experts.{expert_index}");
    let (gate_packed_dst, up_packed_dst) = gate_up_packed
        .split_at_mut_checked(gate_up_packed.len() / 2)
        .unwrap_or((&mut [], &mut []));
    let (gate_scale_dst, up_scale_dst) = gate_up_block_scales
        .split_at_mut_checked(gate_up_block_scales.len() / 2)
        .unwrap_or((&mut [], &mut []));

    read_tensor_exact_into(
        checkpoint,
        &format!("{expert_prefix}.gate_proj.weight"),
        gate_packed_dst,
    )
    .and_then(|()| {
        read_tensor_exact_into(
            checkpoint,
            &format!("{expert_prefix}.up_proj.weight"),
            up_packed_dst,
        )
    })
    .and_then(|()| {
        read_tensor_exact_into(
            checkpoint,
            &format!("{expert_prefix}.gate_proj.weight_scale"),
            gate_scale_dst,
        )
    })
    .and_then(|()| {
        read_tensor_exact_into(
            checkpoint,
            &format!("{expert_prefix}.up_proj.weight_scale"),
            up_scale_dst,
        )
    })
    .and_then(|()| {
        read_tensor_exact_into(
            checkpoint,
            &format!("{expert_prefix}.down_proj.weight"),
            down_packed,
        )
    })
    .and_then(|()| {
        read_tensor_exact_into(
            checkpoint,
            &format!("{expert_prefix}.down_proj.weight_scale"),
            down_block_scales,
        )
    })
    .and_then(|()| read_one_nvfp4_expert_scales(checkpoint, &expert_prefix))
}

fn stage_all_nvfp4_experts(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    Nvfp4ExpertStagingBuffers {
        gate_up_packed,
        gate_up_block_scales,
        down_packed,
        down_block_scales,
        gu_packed_stride,
        gu_scale_stride,
        down_packed_stride,
        down_scale_stride,
    }: &mut Nvfp4ExpertStagingBuffers,
    mlp_prefix: &str,
    experts: usize,
) -> Result<Nvfp4LayerScales, Qwen4CudaBackendError> {
    let mut shared_gate_up_input_scale = 0.0_f32;
    let mut gate_w2_scales = Vec::with_capacity(experts);
    let mut up_w2_scales = Vec::with_capacity(experts);
    let mut down_input_scale_bytes = Vec::with_capacity(experts.saturating_mul(8));
    let mut down_acc_scale_bytes = Vec::with_capacity(experts.saturating_mul(4));

    gate_up_packed
        .chunks_exact_mut(*gu_packed_stride)
        .zip(gate_up_block_scales.chunks_exact_mut(*gu_scale_stride))
        .zip(down_packed.chunks_exact_mut(*down_packed_stride))
        .zip(down_block_scales.chunks_exact_mut(*down_scale_stride))
        .enumerate()
        .try_for_each(
            |(
                expert_index,
                (((gate_up_packed, gate_up_block_scales), down_packed), down_block_scales),
            )| {
                stage_one_nvfp4_expert(
                    checkpoint,
                    Nvfp4ExpertStagingSlices {
                        gate_up_packed,
                        gate_up_block_scales,
                        down_packed,
                        down_block_scales,
                    },
                    mlp_prefix,
                    expert_index,
                )
                .map(
                    |Nvfp4ExpertScaleSummary {
                         shared_gate_up_input_scale: expert_shared_scale,
                         gate_w2_scale,
                         up_w2_scale,
                         down_input_scale_bytes: expert_down_in,
                         down_acc_scale_bytes: expert_down_acc,
                     }| {
                        shared_gate_up_input_scale =
                            shared_gate_up_input_scale.max(expert_shared_scale);
                        gate_w2_scales.push(gate_w2_scale);
                        up_w2_scales.push(up_w2_scale);
                        down_input_scale_bytes.extend_from_slice(&expert_down_in);
                        down_acc_scale_bytes.extend_from_slice(&expert_down_acc);
                    },
                )
            },
        )
        .map(|()| {
            let gate_up_acc_bytes = gate_w2_scales
                .iter()
                .zip(&up_w2_scales)
                .flat_map(|(&gate_w2, &up_w2)| {
                    [
                        (shared_gate_up_input_scale * gate_w2).to_le_bytes(),
                        (shared_gate_up_input_scale * up_w2).to_le_bytes(),
                    ]
                    .into_iter()
                    .flatten()
                })
                .collect();
            Nvfp4LayerScales {
                shared_gate_up_input_scale,
                gate_up_acc_bytes,
                down_input_scale_bytes,
                down_acc_scale_bytes,
            }
        })
}

const MTP_NVFP4_INPUT_SCALE: f32 = 0.025_f32;
const NVFP4_MAX_FINITE_PRODUCT: f32 = 448.0_f32 * 6.0_f32;

fn quantize_bf16_matrix_rows_to_nvfp4(
    bf16_bytes: &[u8],
    input_columns: usize,
    packed_dst: &mut [u8],
    scales_dst: &mut [u8],
) -> f32 {
    let row_bf16_bytes = input_columns.saturating_mul(size_of::<u16>());
    let packed_row_bytes = input_columns / 2;
    let scale_row_bytes = input_columns / 16;

    let absmax = bf16_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| Bf16Dtype::value_of_bits(u16::from_le_bytes(pair)).abs())
        .fold(0.0_f32, f32::max);
    let w2_scale = (absmax / NVFP4_MAX_FINITE_PRODUCT).max(f32::MIN_POSITIVE);
    let global = Nvfp4InputGlobalScale::of_global_scale(1.0_f32 / w2_scale);
    let mut row_f32 = vec![0.0_f32; input_columns];

    for ((raw_row, packed_row), scale_row) in bf16_bytes
        .chunks_exact(row_bf16_bytes)
        .zip(packed_dst.chunks_exact_mut(packed_row_bytes))
        .zip(scales_dst.chunks_exact_mut(scale_row_bytes))
    {
        for (dst, &pair) in row_f32.iter_mut().zip(raw_row.as_chunks::<2>().0) {
            *dst = Bf16Dtype::value_of_bits(u16::from_le_bytes(pair));
        }
        let _: Result<(), _> = Nvfp4TokenRow::quantized(&row_f32, global).map(
            |Nvfp4TokenRow {
                 packed_codes,
                 block_scale_codes,
             }| {
                packed_row.copy_from_slice(&packed_codes);
                scale_row.copy_from_slice(&block_scale_codes);
            },
        );
    }
    w2_scale
}

fn quantize_bf16_expert_chunk(
    &Bf16ExpertChunkDimensions {
        hidden,
        inter,
        gu_bf16_bytes,
        down_bf16_bytes,
        gu_packed_stride,
        gu_scale_stride,
        down_packed_stride,
        down_scale_stride,
    }: &Bf16ExpertChunkDimensions,
    Bf16ExpertChunkSlices {
        gu_raw,
        down_raw,
        gu_packed,
        gu_scales,
        down_packed,
        down_scales,
        gate_w2,
        up_w2,
        down_w2,
    }: Bf16ExpertChunkSlices<'_>,
) {
    for ((((((((e_gu_raw, e_d_raw), e_gu_p), e_gu_sc), e_d_p), e_d_sc), eg), eu), ed) in gu_raw
        .chunks_exact(gu_bf16_bytes)
        .zip(down_raw.chunks_exact(down_bf16_bytes))
        .zip(gu_packed.chunks_exact_mut(gu_packed_stride))
        .zip(gu_scales.chunks_exact_mut(gu_scale_stride))
        .zip(down_packed.chunks_exact_mut(down_packed_stride))
        .zip(down_scales.chunks_exact_mut(down_scale_stride))
        .zip(gate_w2.iter_mut())
        .zip(up_w2.iter_mut())
        .zip(down_w2.iter_mut())
    {
        let (g_raw, u_raw) = e_gu_raw
            .split_at_checked(e_gu_raw.len() / 2)
            .unwrap_or((&[], &[]));
        let (gp_dst, up_dst) = e_gu_p
            .split_at_mut_checked(e_gu_p.len() / 2)
            .unwrap_or((&mut [], &mut []));
        let (gsc_dst, usc_dst) = e_gu_sc
            .split_at_mut_checked(e_gu_sc.len() / 2)
            .unwrap_or((&mut [], &mut []));
        *eg = quantize_bf16_matrix_rows_to_nvfp4(g_raw, hidden, gp_dst, gsc_dst);
        *eu = quantize_bf16_matrix_rows_to_nvfp4(u_raw, hidden, up_dst, usc_dst);
        *ed = quantize_bf16_matrix_rows_to_nvfp4(e_d_raw, inter, e_d_p, e_d_sc);
    }
}

fn encode_mtp_nvfp4_layer_scales(
    gate_w2_scales: &[f32],
    up_w2_scales: &[f32],
    down_w2_scales: &[f32],
) -> Nvfp4LayerScales {
    let down_in_bytes = encode_input_global_scale_bytes(MTP_NVFP4_INPUT_SCALE);
    let gate_up_acc_bytes = gate_w2_scales
        .iter()
        .zip(up_w2_scales)
        .flat_map(|(&g_w2, &u_w2)| {
            [
                (MTP_NVFP4_INPUT_SCALE * g_w2).to_le_bytes(),
                (MTP_NVFP4_INPUT_SCALE * u_w2).to_le_bytes(),
            ]
            .into_iter()
            .flatten()
        })
        .collect();
    let down_input_scale_bytes: Vec<u8> = (0..down_w2_scales.len())
        .flat_map(|_| down_in_bytes)
        .collect();
    let down_acc_scale_bytes: Vec<u8> = down_w2_scales
        .iter()
        .flat_map(|&d_w2| (MTP_NVFP4_INPUT_SCALE * d_w2).to_le_bytes())
        .collect();
    Nvfp4LayerScales {
        shared_gate_up_input_scale: MTP_NVFP4_INPUT_SCALE,
        gate_up_acc_bytes,
        down_input_scale_bytes,
        down_acc_scale_bytes,
    }
}

fn read_checked_bf16_tensor_bytes(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    name: &str,
    expected_bytes: usize,
) -> Result<Vec<u8>, Qwen4CudaBackendError> {
    read_tensor_bytes(checkpoint, name).and_then(|bytes| {
        (bytes.len() == expected_bytes)
            .then_some(bytes)
            .ok_or_else(|| Qwen4CudaBackendError::CheckpointTensorInvalid {
                name: name.to_owned(),
                reason: "BF16 routed expert tensor byte length mismatch",
            })
    })
}

fn stage_bf16_experts_as_nvfp4(
    checkpoint: &ValidatedSafetensorsCheckpoint,
    &Qwen4ModelDimensions {
        routed_expert_count,
        hidden_size,
        routed_expert_intermediate_size,
        ..
    }: &Qwen4ModelDimensions,
    Nvfp4ExpertStagingBuffers {
        gate_up_packed,
        gate_up_block_scales,
        down_packed,
        down_block_scales,
        gu_packed_stride,
        gu_scale_stride,
        down_packed_stride,
        down_scale_stride,
    }: &mut Nvfp4ExpertStagingBuffers,
    mlp_prefix: &str,
) -> Result<Nvfp4LayerScales, Qwen4CudaBackendError> {
    let experts = routed_expert_count.get() as usize;
    let hidden = hidden_size.get() as usize;
    let inter = routed_expert_intermediate_size.get() as usize;
    let chunk_dims = Bf16ExpertChunkDimensions {
        hidden,
        inter,
        gu_bf16_bytes: inter
            .saturating_mul(2)
            .saturating_mul(hidden)
            .saturating_mul(size_of::<u16>()),
        down_bf16_bytes: hidden
            .saturating_mul(inter)
            .saturating_mul(size_of::<u16>()),
        gu_packed_stride: *gu_packed_stride,
        gu_scale_stride: *gu_scale_stride,
        down_packed_stride: *down_packed_stride,
        down_scale_stride: *down_scale_stride,
    };

    read_checked_bf16_tensor_bytes(
        checkpoint,
        &format!("{mlp_prefix}.experts.gate_up_proj"),
        experts.saturating_mul(chunk_dims.gu_bf16_bytes),
    )
    .and_then(|gate_up_bf16| {
        read_checked_bf16_tensor_bytes(
            checkpoint,
            &format!("{mlp_prefix}.experts.down_proj"),
            experts.saturating_mul(chunk_dims.down_bf16_bytes),
        )
        .and_then(|down_bf16| {
            let mut gate_w2_scales = vec![1.0_f32; experts];
            let mut up_w2_scales = vec![1.0_f32; experts];
            let mut down_w2_scales = vec![1.0_f32; experts];
            let worker_count = thread::available_parallelism()
                .map_or(1, NonZeroUsize::get)
                .min(experts.max(1));
            let per_worker = experts.div_ceil(worker_count);

            thread::scope(|scope| {
                gate_up_bf16
                    .chunks(per_worker.saturating_mul(chunk_dims.gu_bf16_bytes))
                    .zip(down_bf16.chunks(per_worker.saturating_mul(chunk_dims.down_bf16_bytes)))
                    .zip(
                        gate_up_packed
                            .chunks_mut(per_worker.saturating_mul(chunk_dims.gu_packed_stride)),
                    )
                    .zip(
                        gate_up_block_scales
                            .chunks_mut(per_worker.saturating_mul(chunk_dims.gu_scale_stride)),
                    )
                    .zip(
                        down_packed
                            .chunks_mut(per_worker.saturating_mul(chunk_dims.down_packed_stride)),
                    )
                    .zip(
                        down_block_scales
                            .chunks_mut(per_worker.saturating_mul(chunk_dims.down_scale_stride)),
                    )
                    .zip(gate_w2_scales.chunks_mut(per_worker))
                    .zip(up_w2_scales.chunks_mut(per_worker))
                    .zip(down_w2_scales.chunks_mut(per_worker))
                    .try_for_each(
                        |(
                            (
                                (
                                    (
                                        ((((gu_raw, down_raw), gu_packed), gu_scales), down_packed),
                                        down_scales,
                                    ),
                                    gate_w2,
                                ),
                                up_w2,
                            ),
                            down_w2,
                        )| {
                            let dims_ref = &chunk_dims;
                            let slices = Bf16ExpertChunkSlices {
                                gu_raw,
                                down_raw,
                                gu_packed,
                                gu_scales,
                                down_packed,
                                down_scales,
                                gate_w2,
                                up_w2,
                                down_w2,
                            };
                            thread::Builder::new()
                                .spawn_scoped(scope, move || {
                                    quantize_bf16_expert_chunk(dims_ref, slices);
                                })
                                .map(drop)
                                .map_err(Qwen4CudaBackendError::WorkerThreadSpawnFailed)
                        },
                    )
            })
            .map(|()| {
                encode_mtp_nvfp4_layer_scales(&gate_w2_scales, &up_w2_scales, &down_w2_scales)
            })
        })
    })
}

fn upload_nvfp4_routed_experts_from_staging(
    device: &CudaDevice,
    arena: &CudaDeviceRegion,
    experts: usize,
    PlannedNvfp4Routed {
        gate_up_packed,
        gate_up_block_scales,
        gate_up_shared_input_global_scale,
        gate_up_accumulator_scales,
        down_packed,
        down_block_scales,
        down_input_global_scales,
        down_accumulator_scales,
    }: PlannedNvfp4Routed,
    stage: impl FnOnce(
        &mut Nvfp4ExpertStagingBuffers,
    ) -> Result<Nvfp4LayerScales, Qwen4CudaBackendError>,
) -> Result<RoutedExpertWeights, Qwen4CudaBackendError> {
    let mut carver = ArenaCarver::new(arena);
    let buffers = Nvfp4ExpertUploadBuffers {
        gate_up_packed: carver.carve(gate_up_packed),
        gate_up_block_scales: carver.carve(gate_up_block_scales),
        down_packed: carver.carve(down_packed),
        down_block_scales: carver.carve(down_block_scales),
    };
    let gate_up_shared_input_global_scale = carver.carve(gate_up_shared_input_global_scale);
    let gate_up_accumulator_scales = carver.carve(gate_up_accumulator_scales);
    let down_input_global_scales = carver.carve(down_input_global_scales);
    let down_accumulator_scales = carver.carve(down_accumulator_scales);

    carver.finish().and_then(|()| {
        let mut staging = Nvfp4ExpertStagingBuffers::new(&buffers, experts);
        stage(&mut staging).and_then(
            |Nvfp4LayerScales {
                 shared_gate_up_input_scale,
                 gate_up_acc_bytes,
                 down_input_scale_bytes,
                 down_acc_scale_bytes,
             }| {
                device
                    .copy_to_device(&buffers.gate_up_packed, 0, &staging.gate_up_packed)
                    .and_then(|()| {
                        device.copy_to_device(
                            &buffers.gate_up_block_scales,
                            0,
                            &staging.gate_up_block_scales,
                        )
                    })
                    .and_then(|()| {
                        device.copy_to_device(&buffers.down_packed, 0, &staging.down_packed)
                    })
                    .and_then(|()| {
                        device.copy_to_device(
                            &buffers.down_block_scales,
                            0,
                            &staging.down_block_scales,
                        )
                    })
                    .and_then(|()| {
                        device.copy_to_device(
                            &gate_up_shared_input_global_scale,
                            0,
                            &encode_input_global_scale_bytes(shared_gate_up_input_scale),
                        )
                    })
                    .and_then(|()| {
                        device.copy_to_device(&gate_up_accumulator_scales, 0, &gate_up_acc_bytes)
                    })
                    .and_then(|()| {
                        device.copy_to_device(&down_input_global_scales, 0, &down_input_scale_bytes)
                    })
                    .and_then(|()| {
                        device.copy_to_device(&down_accumulator_scales, 0, &down_acc_scale_bytes)
                    })
                    .map_err(Qwen4CudaBackendError::CudaDriver)
                    .map(|()| RoutedExpertWeights::Nvfp4 {
                        gate_up_packed: buffers.gate_up_packed,
                        gate_up_block_scales: buffers.gate_up_block_scales,
                        gate_up_shared_input_global_scale,
                        gate_up_accumulator_scales,
                        down_packed: buffers.down_packed,
                        down_block_scales: buffers.down_block_scales,
                        down_input_global_scales,
                        down_accumulator_scales,
                    })
            },
        )
    })
}

fn upload_nvfp4_routed_experts(
    device: &CudaDevice,
    checkpoint: &ValidatedSafetensorsCheckpoint,
    arena: &CudaDeviceRegion,
    expert_count: NonZeroU32,
    mlp_prefix: &str,
    plan: PlannedNvfp4Routed,
) -> Result<RoutedExpertWeights, Qwen4CudaBackendError> {
    let experts = expert_count.get() as usize;
    upload_nvfp4_routed_experts_from_staging(device, arena, experts, plan, |staging| {
        stage_all_nvfp4_experts(checkpoint, staging, mlp_prefix, experts)
    })
}

fn upload_moe_with_source(
    uploader: &mut WeightUploader<'_>,
    dfloat11_batch: &mut LayerDfloat11Batch,
    dimensions: &Qwen4ModelDimensions,
    &PlannedMoe {
        router_and_shared_gate_up_proj,
        shared_expert_down_proj,
        shared_expert_gate,
        routed,
    }: &PlannedMoe,
    layer_prefix: &str,
    quantize_bf16_experts_to_nvfp4: bool,
) -> PendingMoeWeights {
    let mlp_prefix = format!("{layer_prefix}.mlp");
    let router_gate_name = format!("{mlp_prefix}.gate.weight");
    let shared_gate_name = format!("{mlp_prefix}.shared_expert.gate_proj.weight");
    let shared_up_name = format!("{mlp_prefix}.shared_expert.up_proj.weight");
    let router_and_shared_gate_up_proj = upload_bf16_matrix_concatenated(
        uploader,
        dfloat11_batch,
        router_and_shared_gate_up_proj,
        &[&router_gate_name, &shared_gate_name, &shared_up_name],
    );
    let shared_expert_down_proj = upload_bf16_matrix_raw(
        uploader,
        dfloat11_batch,
        shared_expert_down_proj,
        &format!("{mlp_prefix}.shared_expert.down_proj.weight"),
    );
    let shared_expert_gate = uploader.upload_raw(
        shared_expert_gate,
        &format!("{mlp_prefix}.shared_expert_gate.weight"),
    );

    let routed = match routed {
        PlannedRouted::Nvfp4(nvfp4_plan) => {
            let result = if quantize_bf16_experts_to_nvfp4 {
                let experts = dimensions.routed_expert_count.get() as usize;
                upload_nvfp4_routed_experts_from_staging(
                    uploader.device,
                    uploader.arena,
                    experts,
                    nvfp4_plan,
                    |staging| {
                        stage_bf16_experts_as_nvfp4(
                            uploader.checkpoint,
                            dimensions,
                            staging,
                            &mlp_prefix,
                        )
                    },
                )
            } else {
                upload_nvfp4_routed_experts(
                    uploader.device,
                    uploader.checkpoint,
                    uploader.arena,
                    dimensions.routed_expert_count,
                    &mlp_prefix,
                    nvfp4_plan,
                )
            };
            match result {
                Ok(weights) => weights,
                Err(error) => {
                    let fallback = uploader.record_error(error);
                    RoutedExpertWeights::Bf16 {
                        gate_up_proj: fallback,
                        down_proj: fallback,
                    }
                }
            }
        }
        PlannedRouted::Bf16 {
            gate_up_proj,
            down_proj,
        } => RoutedExpertWeights::Bf16 {
            gate_up_proj: uploader
                .upload_raw(gate_up_proj, &format!("{mlp_prefix}.experts.gate_up_proj")),
            down_proj: uploader.upload_raw(down_proj, &format!("{mlp_prefix}.experts.down_proj")),
        },
    };

    PendingMoeWeights {
        router_and_shared_gate_up_proj,
        shared_expert_down_proj,
        shared_expert_gate,
        routed,
    }
}

fn upload_moe(
    uploader: &mut WeightUploader<'_>,
    dfloat11_batch: &mut LayerDfloat11Batch,
    dimensions: &Qwen4ModelDimensions,
    planned: &PlannedMoe,
    layer_prefix: &str,
) -> PendingMoeWeights {
    upload_moe_with_source(
        uploader,
        dfloat11_batch,
        dimensions,
        planned,
        layer_prefix,
        false,
    )
}

fn upload_mtp(
    uploader: &mut WeightUploader<'_>,
    dimensions: &Qwen4ModelDimensions,
    PlannedMtp {
        pre_fc_norm_embedding,
        pre_fc_norm_hidden,
        fc_embedding,
        fc_hidden,
        attn_hc,
        qsa,
        mlp_hc,
        moe,
        final_hc_mixer,
    }: &PlannedMtp,
) -> Result<MtpLayerWeights, Qwen4CudaBackendError> {
    let mut empty_batch = LayerDfloat11Batch {
        base_index: 0,
        raw_matrices: Vec::new(),
    };
    let pre_fc_norm_embedding =
        uploader.upload_raw(*pre_fc_norm_embedding, "mtp.pre_fc_norm_embedding.weight");
    let pre_fc_norm_hidden =
        uploader.upload_raw(*pre_fc_norm_hidden, "mtp.pre_fc_norm_hidden.weight");
    let fc_embedding = uploader.upload_raw(*fc_embedding, "mtp.fc_embedding.weight");
    let fc_hidden = uploader.upload_raw(*fc_hidden, "mtp.fc_hidden.weight");
    let attn_hc = upload_hyper(uploader, attn_hc, "mtp.layers.0.attn_hyper_connection");
    let qsa = upload_mtp_qsa(uploader, qsa, "mtp.layers.0");
    let mlp_hc = upload_hyper(uploader, mlp_hc, "mtp.layers.0.mlp_hyper_connection");
    let pending_moe = upload_moe_with_source(
        uploader,
        &mut empty_batch,
        dimensions,
        moe,
        "mtp.layers.0",
        true,
    );
    let final_hc_mixer = upload_hyper_mix(uploader, final_hc_mixer, "mtp.hyper_connection_mixer");
    resolve_static_bf16_matrix(pending_moe.router_and_shared_gate_up_proj, &[]).and_then(
        |router_and_shared_gate_up_proj| {
            resolve_static_bf16_matrix(pending_moe.shared_expert_down_proj, &[]).map(
                |shared_expert_down_proj| MtpLayerWeights {
                    pre_fc_norm_embedding,
                    pre_fc_norm_hidden,
                    fc_embedding,
                    fc_hidden,
                    attn_hc,
                    qsa,
                    mlp_hc,
                    moe: MoeLayerWeights {
                        router_and_shared_gate_up_proj,
                        shared_expert_down_proj,
                        shared_expert_gate: pending_moe.shared_expert_gate,
                        routed: pending_moe.routed,
                    },
                    final_hc_mixer,
                },
            )
        },
    )
}

fn bf16_bytes_absmax_parallel(bf16_bytes: &[u8]) -> Result<f32, Qwen4CudaBackendError> {
    let worker_count = thread::available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .min(8);
    let chunk_bytes = bf16_bytes
        .len()
        .div_ceil(worker_count)
        .next_multiple_of(size_of::<u16>())
        .max(size_of::<u16>());
    let mut chunk_maxima = vec![0.0_f32; worker_count];

    thread::scope(|scope| {
        chunk_maxima
            .iter_mut()
            .zip(bf16_bytes.chunks(chunk_bytes))
            .try_for_each(|(slot, chunk)| {
                thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        *slot = chunk
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&pair| Bf16Dtype::value_of_bits(u16::from_le_bytes(pair)).abs())
                            .fold(0.0_f32, f32::max);
                    })
                    .map(drop)
                    .map_err(Qwen4CudaBackendError::WorkerThreadSpawnFailed)
            })
    })
    .map(|()| chunk_maxima.into_iter().fold(0.0_f32, f32::max))
}

fn quantize_lm_head_slice_nvfp4(
    kernels: &KernelFamilies,
    device: &CudaDevice,
    &LmHeadNvfp4SliceTarget {
        bf16_staging_region,
        packed_rows_region,
        block_scale_rows_region,
        input_global_scale_region,
        row_bytes,
        row_bf16_bytes,
    }: &LmHeadNvfp4SliceTarget,
    bytes: &[u8],
    LmHeadSliceRange {
        vocabulary_offset,
        vocabulary_count,
    }: LmHeadSliceRange,
) -> Result<(), Qwen4CudaBackendError> {
    let offset_rows = vocabulary_offset as usize;
    let count_rows = vocabulary_count.get() as usize;
    let src_start = offset_rows.saturating_mul(row_bf16_bytes);
    let src_len = count_rows.saturating_mul(row_bf16_bytes);
    let packed_stride = row_bytes.packed_byte_count().get() as usize;
    let scale_stride = row_bytes.block_scale_byte_count().get() as usize;

    bytes
        .get(src_start..src_start.saturating_add(src_len))
        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
        .and_then(|slice_bytes| {
            bf16_staging_region
                .sub_region(0, src_len)
                .and_then(|staging_slice| {
                    packed_rows_region
                        .sub_region(
                            offset_rows.saturating_mul(packed_stride),
                            count_rows.saturating_mul(packed_stride),
                        )
                        .and_then(|packed_dst| {
                            block_scale_rows_region
                                .sub_region(
                                    offset_rows.saturating_mul(scale_stride),
                                    count_rows.saturating_mul(scale_stride),
                                )
                                .map(|scale_dst| (staging_slice, packed_dst, scale_dst))
                        })
                })
                .map_err(Qwen4CudaBackendError::CudaDeviceRegion)
                .and_then(|(staging_slice, packed_dst, scale_dst)| {
                    device
                        .copy_to_device(&staging_slice, 0, slice_bytes)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                        .and_then(|()| {
                            kernels
                                .activation_quantization()
                                .quantize_nvfp4_token_rows(
                                    device,
                                    QuantizeNvfp4TokenRows {
                                        input_rows: staging_slice,
                                        token_count: vocabulary_count,
                                        row_bytes,
                                        input_global_scale: input_global_scale_region,
                                        quantized_rows: Nvfp4ActivationRowsAndBlockScales {
                                            packed_code_rows: packed_dst,
                                            block_scale_rows: scale_dst,
                                        },
                                    },
                                )
                                .map_err(Qwen4CudaBackendError::ActivationQuantizationKernel)
                        })
                })
        })
}

fn quantize_sliced_lm_head_nvfp4(
    kernels: &KernelFamilies,
    device: &CudaDevice,
    arena: &CudaDeviceRegion,
    hidden_size: NonZeroU32,
    bytes: &[u8],
    slices: &[LmHeadSliceRange],
    PlannedNvfp4DenseWeight {
        packed_rows,
        block_scale_rows,
        input_global_scale,
        accumulator_scale,
        row_bytes,
    }: PlannedNvfp4DenseWeight,
) -> Result<Nvfp4DenseWeight, Qwen4CudaBackendError> {
    bf16_bytes_absmax_parallel(bytes).and_then(|absmax| {
        let w2_scale = (absmax / NVFP4_MAX_FINITE_PRODUCT).max(f32::MIN_POSITIVE);
        let mut carver = ArenaCarver::new(arena);
        let packed_region = carver.carve(packed_rows);
        let scale_region = carver.carve(block_scale_rows);
        let input_scale_region = carver.carve(input_global_scale);
        let acc_scale_region = carver.carve(accumulator_scale);
        let row_bf16_bytes = (hidden_size.get() as usize).saturating_mul(size_of::<u16>());
        let max_slice_bytes = slices
            .iter()
            .map(
                |&LmHeadSliceRange {
                     vocabulary_count, ..
                 }| {
                    (vocabulary_count.get() as usize).saturating_mul(row_bf16_bytes)
                },
            )
            .max()
            .unwrap_or(row_bf16_bytes);

        carver
            .finish()
            .and_then(|()| {
                device
                    .copy_to_device(
                        &input_scale_region,
                        0,
                        &encode_input_global_scale_bytes(w2_scale),
                    )
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
            .and_then(|()| {
                device
                    .allocate_memory(max_slice_bytes)
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
            .and_then(|staging| {
                let target = LmHeadNvfp4SliceTarget {
                    bf16_staging_region: staging.region,
                    packed_rows_region: packed_region,
                    block_scale_rows_region: scale_region,
                    input_global_scale_region: input_scale_region,
                    row_bytes,
                    row_bf16_bytes,
                };
                let quant_res = slices.iter().try_for_each(|&slice| {
                    quantize_lm_head_slice_nvfp4(kernels, device, &target, bytes, slice)
                });
                let free_res = device
                    .free_memory(staging)
                    .map_err(Qwen4CudaBackendError::CudaDriver);
                quant_res.and(free_res)
            })
            .and_then(|()| {
                device
                    .copy_to_device(
                        &input_scale_region,
                        0,
                        &encode_input_global_scale_bytes(MTP_NVFP4_INPUT_SCALE),
                    )
                    .and_then(|()| {
                        device.copy_to_device(
                            &acc_scale_region,
                            0,
                            &(MTP_NVFP4_INPUT_SCALE * w2_scale).to_le_bytes(),
                        )
                    })
                    .map_err(Qwen4CudaBackendError::CudaDriver)
            })
            .map(|()| Nvfp4DenseWeight {
                packed_rows: packed_region,
                block_scale_rows: scale_region,
                input_global_scale: input_scale_region,
                accumulator_scale: acc_scale_region,
                row_bytes,
            })
    })
}

fn upload_dense_lm_head_with_draft(
    kernels: &KernelFamilies,
    uploader: &mut WeightUploader<'_>,
    vocabulary_size: NonZeroU32,
    slice_plan: ArenaSlicePlan,
    draft_plan: Option<PlannedNvfp4DenseWeight>,
) -> Result<PendingUploadedLmHead, Qwen4CudaBackendError> {
    let Some(PlannedNvfp4DenseWeight {
        packed_rows,
        block_scale_rows,
        input_global_scale,
        accumulator_scale,
        row_bytes,
    }) = draft_plan
    else {
        return Ok(PendingUploadedLmHead {
            lm_head: PendingLmHead::Uncompressed(uploader.upload_raw(slice_plan, "lm_head.weight")),
            mtp_draft_lm_head: None,
        });
    };

    read_tensor_bytes(uploader.checkpoint, "lm_head.weight").and_then(|bytes| {
        uploader
            .upload_checked_bytes(slice_plan, "lm_head.weight", &bytes)
            .and_then(|lm_head_region| {
                bf16_bytes_absmax_parallel(&bytes).and_then(|absmax| {
                    let w2_scale = (absmax / NVFP4_MAX_FINITE_PRODUCT).max(f32::MIN_POSITIVE);
                    let mut carver = ArenaCarver::new(uploader.arena);
                    let packed_region = carver.carve(packed_rows);
                    let scale_region = carver.carve(block_scale_rows);
                    let input_scale_region = carver.carve(input_global_scale);
                    let acc_scale_region = carver.carve(accumulator_scale);

                    carver
                        .finish()
                        .and_then(|()| {
                            uploader
                                .device
                                .copy_to_device(
                                    &input_scale_region,
                                    0,
                                    &encode_input_global_scale_bytes(w2_scale),
                                )
                                .map_err(Qwen4CudaBackendError::CudaDriver)
                        })
                        .and_then(|()| {
                            kernels
                                .activation_quantization()
                                .quantize_nvfp4_token_rows(
                                    uploader.device,
                                    QuantizeNvfp4TokenRows {
                                        input_rows: lm_head_region,
                                        token_count: vocabulary_size,
                                        row_bytes,
                                        input_global_scale: input_scale_region,
                                        quantized_rows: Nvfp4ActivationRowsAndBlockScales {
                                            packed_code_rows: packed_region,
                                            block_scale_rows: scale_region,
                                        },
                                    },
                                )
                                .map_err(Qwen4CudaBackendError::ActivationQuantizationKernel)
                        })
                        .and_then(|()| {
                            uploader
                                .device
                                .copy_to_device(
                                    &input_scale_region,
                                    0,
                                    &encode_input_global_scale_bytes(MTP_NVFP4_INPUT_SCALE),
                                )
                                .and_then(|()| {
                                    uploader.device.copy_to_device(
                                        &acc_scale_region,
                                        0,
                                        &(MTP_NVFP4_INPUT_SCALE * w2_scale).to_le_bytes(),
                                    )
                                })
                                .map_err(Qwen4CudaBackendError::CudaDriver)
                        })
                        .map(|()| PendingUploadedLmHead {
                            lm_head: PendingLmHead::Uncompressed(lm_head_region),
                            mtp_draft_lm_head: Some(Nvfp4DenseWeight {
                                packed_rows: packed_region,
                                block_scale_rows: scale_region,
                                input_global_scale: input_scale_region,
                                accumulator_scale: acc_scale_region,
                                row_bytes,
                            }),
                        })
                })
            })
    })
}

fn upload_dfloat11_lm_head_with_draft(
    kernels: &KernelFamilies,
    WeightUploader {
        device,
        checkpoint,
        arena,
        ..
    }: &WeightUploader<'_>,
    dfloat11: &mut Dfloat11WeightUploader,
    vocabulary_size: NonZeroU32,
    hidden_size: NonZeroU32,
    expected_bytes: usize,
    draft_plan: Option<PlannedNvfp4DenseWeight>,
) -> Result<PendingUploadedLmHead, Qwen4CudaBackendError> {
    read_checked_concatenated_bytes(checkpoint, &["lm_head.weight"], expected_bytes).and_then(
        |bytes| {
            let slices = LmHeadSliceRange::split_vocabulary(vocabulary_size, hidden_size);
            draft_plan
                .map(|plan| {
                    quantize_sliced_lm_head_nvfp4(
                        kernels,
                        device,
                        arena,
                        hidden_size,
                        &bytes,
                        &slices,
                        plan,
                    )
                })
                .transpose()
                .and_then(|mtp_draft_lm_head| {
                    let row_bf16_bytes =
                        (hidden_size.get() as usize).saturating_mul(size_of::<u16>());
                    slices
                        .iter()
                        .map(
                            |&LmHeadSliceRange {
                                 vocabulary_offset,
                                 vocabulary_count,
                             }| {
                                let start =
                                    (vocabulary_offset as usize).saturating_mul(row_bf16_bytes);
                                let len = (vocabulary_count.get() as usize)
                                    .saturating_mul(row_bf16_bytes);
                                bytes
                                    .get(start..start.saturating_add(len))
                                    .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                            },
                        )
                        .collect::<Result<Vec<&[u8]>, Qwen4CudaBackendError>>()
                        .and_then(|slice_refs| dfloat11.encode_batch_parallel(&slice_refs))
                        .map(|matrix_indices| {
                            let pending_slices: Vec<PendingLmHeadSlice> = slices
                                .into_iter()
                                .zip(matrix_indices)
                                .map(|(range, matrix_index)| PendingLmHeadSlice {
                                    range,
                                    matrix_index,
                                })
                                .collect();
                            PendingUploadedLmHead {
                                lm_head: PendingLmHead::Dfloat11Sliced(pending_slices),
                                mtp_draft_lm_head,
                            }
                        })
                })
        },
    )
}

fn upload_lm_head_and_draft_nvfp4(
    kernels: &KernelFamilies,
    uploader: &mut WeightUploader<'_>,
    dfloat11: &mut Dfloat11WeightUploader,
    &Qwen4ModelDimensions {
        vocabulary_size,
        hidden_size,
        ..
    }: &Qwen4ModelDimensions,
    lm_head_plan: PlannedBf16Matrix,
    draft_plan: Option<PlannedNvfp4DenseWeight>,
) -> Result<PendingUploadedLmHead, Qwen4CudaBackendError> {
    match lm_head_plan {
        PlannedBf16Matrix::Uncompressed(slice_plan) => upload_dense_lm_head_with_draft(
            kernels,
            uploader,
            vocabulary_size,
            slice_plan,
            draft_plan,
        ),
        PlannedBf16Matrix::Dfloat11 { expected_bytes } => upload_dfloat11_lm_head_with_draft(
            kernels,
            uploader,
            dfloat11,
            vocabulary_size,
            hidden_size,
            expected_bytes,
            draft_plan,
        ),
    }
}

fn upload_embed_tokens(
    uploader: &mut WeightUploader<'_>,
    dimensions: &Qwen4ModelDimensions,
    embed_plan: Option<ArenaSlicePlan>,
) -> Result<UploadedEmbedTokens, Qwen4CudaBackendError> {
    if let Some(plan) = embed_plan {
        return Ok(UploadedEmbedTokens {
            embed_tokens_host: None,
            embed_tokens: uploader.upload_raw(plan, "model.language_model.embed_tokens.weight"),
        });
    }
    usize::try_from(dimensions.embed_tokens_byte_count())
        .ok()
        .and_then(NonZeroUsize::new)
        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
        .and_then(|embed_bytes| {
            CudaMappedPinnedHostAllocation::new(uploader.device, embed_bytes)
                .map_err(Qwen4CudaBackendError::CudaDriver)
        })
        .and_then(|mut host_alloc| {
            read_tensor_exact_into(
                uploader.checkpoint,
                "model.language_model.embed_tokens.weight",
                host_alloc.as_mut_slice(),
            )
            .map(|()| {
                let embed_tokens = host_alloc.device_region();
                UploadedEmbedTokens {
                    embed_tokens_host: Some(host_alloc),
                    embed_tokens,
                }
            })
        })
}

fn resolve_pending_layers(
    pending_layers: Vec<PendingLayerWeights>,
    matrices: &[Dfloat11DeviceMatrix],
) -> Result<Vec<DecoderLayerWeights>, Qwen4CudaBackendError> {
    pending_layers
        .into_iter()
        .map(
            |PendingLayerWeights {
                 attn_hc,
                 attention,
                 mlp_hc,
                 moe,
                 ple,
             }| {
                let attention_res = match attention {
                    PendingAttentionWeights::Gdn {
                        gdn_layer_index,
                        weights,
                    } => resolve_static_bf16_matrix(weights.in_proj_qkv_gate_decay_beta, matrices)
                        .and_then(|in_proj_qkv_gate_decay_beta| {
                            resolve_static_bf16_matrix(weights.out_proj, matrices).map(|out_proj| {
                                AttentionLayerWeights::Gdn {
                                    gdn_layer_index,
                                    weights: GdnLayerWeights {
                                        decay_rates_f64: weights.decay_rates_f64,
                                        dt_biases_f64: weights.dt_biases_f64,
                                        conv1d_f32: weights.conv1d_f32,
                                        in_proj_qkv_gate_decay_beta,
                                        norm_f32: weights.norm_f32,
                                        out_proj,
                                    },
                                }
                            })
                        }),
                    PendingAttentionWeights::Qsa {
                        qsa_layer_index,
                        weights,
                    } => resolve_static_bf16_matrix(weights.in_proj_qkv_indexer, matrices)
                        .and_then(|in_proj_qkv_indexer| {
                            resolve_static_bf16_matrix(weights.o_proj, matrices).map(|o_proj| {
                                AttentionLayerWeights::Qsa {
                                    qsa_layer_index,
                                    weights: QsaLayerWeights {
                                        in_proj_qkv_indexer,
                                        o_proj,
                                        q_norm: weights.q_norm,
                                        k_norm: weights.k_norm,
                                        indexer_q_norm: weights.indexer_q_norm,
                                        indexer_k_norm: weights.indexer_k_norm,
                                    },
                                }
                            })
                        }),
                };
                attention_res.and_then(|attention| {
                    resolve_static_bf16_matrix(moe.router_and_shared_gate_up_proj, matrices)
                        .and_then(|router_and_shared_gate_up_proj| {
                            resolve_static_bf16_matrix(moe.shared_expert_down_proj, matrices).map(
                                |shared_expert_down_proj| MoeLayerWeights {
                                    router_and_shared_gate_up_proj,
                                    shared_expert_down_proj,
                                    shared_expert_gate: moe.shared_expert_gate,
                                    routed: moe.routed,
                                },
                            )
                        })
                        .and_then(|moe| {
                            ple.map(
                                |PendingPleWeights {
                                     conv1d,
                                     key_value_proj,
                                     norm_conv,
                                     norm_key,
                                     norm_query,
                                 }| {
                                    resolve_static_bf16_matrix(key_value_proj, matrices).map(
                                        |key_value_proj| PleLayerWeights {
                                            conv1d,
                                            key_value_proj,
                                            norm_conv,
                                            norm_key,
                                            norm_query,
                                        },
                                    )
                                },
                            )
                            .transpose()
                            .map(|ple| DecoderLayerWeights {
                                attn_hc,
                                attention,
                                mlp_hc,
                                moe,
                                ple,
                            })
                        })
                })
            },
        )
        .collect()
}

fn resolve_pending_lm_head(
    pending: PendingLmHead,
    matrices: &[Dfloat11DeviceMatrix],
) -> Result<LmHeadWeight, Qwen4CudaBackendError> {
    match pending {
        PendingLmHead::Uncompressed(region) => Ok(LmHeadWeight::Uncompressed(region)),
        PendingLmHead::Dfloat11Sliced(slices) => slices
            .into_iter()
            .map(
                |PendingLmHeadSlice {
                     range:
                         LmHeadSliceRange {
                             vocabulary_offset,
                             vocabulary_count,
                         },
                     matrix_index,
                 }| {
                    matrices
                        .get(matrix_index)
                        .copied()
                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                        .map(|matrix| Dfloat11LmHeadSlice {
                            matrix,
                            vocabulary_offset,
                            vocabulary_count,
                        })
                },
            )
            .collect::<Result<Vec<Dfloat11LmHeadSlice>, Qwen4CudaBackendError>>()
            .map(LmHeadWeight::Dfloat11Sliced),
    }
}

fn upload_rotary_inv_freq(
    device: &CudaDevice,
    &Qwen4ModelDimensions {
        full_attention_rotary_dim,
        rope_theta,
        ..
    }: &Qwen4ModelDimensions,
    rotary_inv_freq_f32: ArenaSlicePlan,
    arena: &CudaDeviceRegion,
) -> Result<CudaDeviceRegion, Qwen4CudaBackendError> {
    let rotary_dim_u16 = u16::try_from(full_attention_rotary_dim.get()).unwrap_or(0);
    let rotary_width_float = f32::from(rotary_dim_u16);
    let inv_freq_bytes: Vec<u8> = (0..rotary_dim_u16)
        .step_by(2)
        .flat_map(|even_dim| {
            rope_theta
                .powf(-f32::from(even_dim) / rotary_width_float)
                .to_le_bytes()
        })
        .collect();
    rotary_inv_freq_f32.carve(arena).and_then(|region| {
        device
            .copy_to_device(&region, 0, &inv_freq_bytes)
            .map_err(Qwen4CudaBackendError::CudaDriver)
            .map(|()| region)
    })
}

fn upload_planned_layers(
    uploader: &mut WeightUploader<'_>,
    dfloat11: &mut Dfloat11WeightUploader,
    dimensions: &Qwen4ModelDimensions,
    planned_layers: &[PlannedLayer],
) -> Result<Vec<PendingLayerWeights>, Qwen4CudaBackendError> {
    planned_layers
        .iter()
        .enumerate()
        .map(|(layer_index, layer_plan)| {
            let layer_prefix = format!("model.language_model.layers.{layer_index}");
            let mut layer_batch = LayerDfloat11Batch {
                base_index: dfloat11.encoded_count(),
                raw_matrices: Vec::new(),
            };
            let attn_hc = upload_hyper(
                uploader,
                &layer_plan.attn_hc,
                &format!("{layer_prefix}.attn_hyper_connection"),
            );
            let attention = match &layer_plan.attention {
                PlannedAttention::Gdn {
                    gdn_layer_index,
                    plan,
                } => PendingAttentionWeights::Gdn {
                    gdn_layer_index: *gdn_layer_index,
                    weights: upload_gdn(uploader, &mut layer_batch, plan, &layer_prefix),
                },
                PlannedAttention::Qsa {
                    qsa_layer_index,
                    plan,
                } => PendingAttentionWeights::Qsa {
                    qsa_layer_index: *qsa_layer_index,
                    weights: upload_qsa(uploader, &mut layer_batch, plan, &layer_prefix),
                },
            };
            let mlp_hc = upload_hyper(
                uploader,
                &layer_plan.mlp_hc,
                &format!("{layer_prefix}.mlp_hyper_connection"),
            );
            let moe = upload_moe(
                uploader,
                &mut layer_batch,
                dimensions,
                &layer_plan.moe,
                &layer_prefix,
            );
            let ple = layer_plan
                .ple
                .as_ref()
                .map(|plan| upload_ple(uploader, &mut layer_batch, plan, &layer_prefix));

            let batch_refs: Vec<&[u8]> =
                layer_batch.raw_matrices.iter().map(Vec::as_slice).collect();
            dfloat11
                .encode_batch_parallel(&batch_refs)
                .map(|_| PendingLayerWeights {
                    attn_hc,
                    attention,
                    mlp_hc,
                    moe,
                    ple,
                })
        })
        .collect()
}

fn upload_planned_weights(
    kernels: &KernelFamilies,
    checkpoint: &ValidatedSafetensorsCheckpoint,
    dimensions: &Qwen4ModelDimensions,
    PlannedWeights {
        embed_tokens,
        lm_head,
        mtp_draft_lm_head,
        final_hc_mixer,
        rotary_inv_freq_f32,
        layers: planned_layers,
        mtp: planned_mtp,
        ..
    }: &PlannedWeights,
    arena: &CudaDeviceRegion,
) -> Result<UploadedWeights, Qwen4CudaBackendError> {
    let device = kernels.device();
    let mut uploader = WeightUploader::new(device, checkpoint, arena);
    let mut dfloat11 = Dfloat11WeightUploader::new();

    upload_embed_tokens(&mut uploader, dimensions, *embed_tokens).and_then(
        |UploadedEmbedTokens {
             embed_tokens_host,
             embed_tokens: embed_tokens_region,
         }| {
            upload_lm_head_and_draft_nvfp4(
                kernels,
                &mut uploader,
                &mut dfloat11,
                dimensions,
                *lm_head,
                *mtp_draft_lm_head,
            )
            .and_then(
                |PendingUploadedLmHead {
                     lm_head: pending_lm_head,
                     mtp_draft_lm_head,
                 }| {
                    let final_hc_mixer = upload_hyper_mix(
                        &mut uploader,
                        final_hc_mixer,
                        "model.language_model.hyper_connection_mixer",
                    );
                    upload_rotary_inv_freq(device, dimensions, *rotary_inv_freq_f32, arena)
                        .and_then(|rotary_inv_freq_f32| {
                            upload_planned_layers(
                                &mut uploader,
                                &mut dfloat11,
                                dimensions,
                                planned_layers,
                            )
                            .and_then(|pending_layers| {
                                upload_mtp(&mut uploader, dimensions, planned_mtp).and_then(|mtp| {
                                    uploader.finish().and_then(|()| {
                                        dfloat11
                                            .upload_and_resolve(device, |dfloat11_matrices| {
                                                resolve_pending_lm_head(
                                                    pending_lm_head,
                                                    dfloat11_matrices,
                                                )
                                                .and_then(|lm_head| {
                                                    resolve_pending_layers(
                                                        pending_layers,
                                                        dfloat11_matrices,
                                                    )
                                                    .and_then(|layers| {
                                                        device
                                                            .synchronize()
                                                            .map_err(
                                                                Qwen4CudaBackendError::CudaDriver,
                                                            )
                                                            .map(|()| (lm_head, layers))
                                                    })
                                                })
                                            })
                                            .map(
                                                |ResolvedDfloat11Upload {
                                                     allocation: dfloat11_allocation,
                                                     value: (lm_head, layers),
                                                 }| {
                                                    UploadedWeights {
                                                    dfloat11_allocation,
                                                    embed_tokens_host,
                                                    embed_tokens: embed_tokens_region,
                                                    lm_head,
                                                    mtp_draft_lm_head,
                                                    final_hc_mixer,
                                                    rotary_inv_freq_f32,
                                                    layers,
                                                    mtp,
                                                }
                                            })
                                    })
                                })
                            })
                        })
                },
            )
        },
    )
}

struct LmHeadNvfp4SliceTarget {
    bf16_staging_region: CudaDeviceRegion,
    packed_rows_region: CudaDeviceRegion,
    block_scale_rows_region: CudaDeviceRegion,
    input_global_scale_region: CudaDeviceRegion,
    row_bytes: Nvfp4RowBytes,
    row_bf16_bytes: usize,
}

struct Bf16ExpertChunkDimensions {
    hidden: usize,
    inter: usize,
    gu_bf16_bytes: usize,
    down_bf16_bytes: usize,
    gu_packed_stride: usize,
    gu_scale_stride: usize,
    down_packed_stride: usize,
    down_scale_stride: usize,
}

struct Bf16ExpertChunkSlices<'chunk> {
    gu_raw: &'chunk [u8],
    down_raw: &'chunk [u8],
    gu_packed: &'chunk mut [u8],
    gu_scales: &'chunk mut [u8],
    down_packed: &'chunk mut [u8],
    down_scales: &'chunk mut [u8],
    gate_w2: &'chunk mut [f32],
    up_w2: &'chunk mut [f32],
    down_w2: &'chunk mut [f32],
}

struct WeightUploader<'upload> {
    device: &'upload CudaDevice,
    checkpoint: &'upload ValidatedSafetensorsCheckpoint,
    arena: &'upload CudaDeviceRegion,
    first_error: Option<Qwen4CudaBackendError>,
}

impl<'upload> WeightUploader<'upload> {
    const fn new(
        device: &'upload CudaDevice,
        checkpoint: &'upload ValidatedSafetensorsCheckpoint,
        arena: &'upload CudaDeviceRegion,
    ) -> Self {
        Self {
            device,
            checkpoint,
            arena,
            first_error: None,
        }
    }

    fn finish(self) -> Result<(), Qwen4CudaBackendError> {
        self.first_error.map_or(Ok(()), Err)
    }

    fn record_error(&mut self, error: Qwen4CudaBackendError) -> CudaDeviceRegion {
        let _: &mut Qwen4CudaBackendError = self.first_error.get_or_insert(error);
        *self.arena
    }

    fn record_upload(
        &mut self,
        upload: impl FnOnce(&Self) -> Result<CudaDeviceRegion, Qwen4CudaBackendError>,
    ) -> CudaDeviceRegion {
        match upload(self) {
            Ok(region) => region,
            Err(error) => self.record_error(error),
        }
    }

    fn upload_bf16_to_f32(&mut self, plan: ArenaSlicePlan, name: &str) -> CudaDeviceRegion {
        self.record_upload(|uploader| {
            decode_bf16_values(uploader.checkpoint, name)
                .map(|values| {
                    values
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect::<Vec<u8>>()
                })
                .and_then(|bytes| uploader.upload_checked_bytes(plan, name, &bytes))
        })
    }

    fn upload_bf16_to_f64(
        &mut self,
        plan: ArenaSlicePlan,
        name: &str,
        transform: impl Fn(f64) -> f64,
    ) -> CudaDeviceRegion {
        self.record_upload(|uploader| {
            decode_bf16_values(uploader.checkpoint, name)
                .map(|values| {
                    values
                        .into_iter()
                        .flat_map(|value| transform(f64::from(value)).to_le_bytes())
                        .collect::<Vec<u8>>()
                })
                .and_then(|bytes| uploader.upload_checked_bytes(plan, name, &bytes))
        })
    }

    fn upload_checked_bytes(
        &self,
        plan: ArenaSlicePlan,
        name: &str,
        bytes: &[u8],
    ) -> Result<CudaDeviceRegion, Qwen4CudaBackendError> {
        plan.carve(self.arena).and_then(|region| {
            (bytes.len() == region.byte_count)
                .then_some(bytes)
                .ok_or_else(|| Qwen4CudaBackendError::CheckpointTensorInvalid {
                    name: name.to_owned(),
                    reason: "tensor byte count does not match planned weight region",
                })
                .and_then(|checked| {
                    self.device
                        .copy_to_device(&region, 0, checked)
                        .map_err(Qwen4CudaBackendError::CudaDriver)
                        .map(|()| region)
                })
        })
    }

    fn upload_concatenated_raw(
        &mut self,
        plan: ArenaSlicePlan,
        names: &[&str],
    ) -> CudaDeviceRegion {
        let first_name = names.first().copied().unwrap_or_default();
        self.record_upload(|uploader| {
            names
                .iter()
                .try_fold(
                    Vec::with_capacity(plan.byte_count),
                    |mut combined, &name| {
                        read_tensor_bytes(uploader.checkpoint, name).map(|bytes| {
                            combined.extend_from_slice(&bytes);
                            combined
                        })
                    },
                )
                .and_then(|combined| uploader.upload_checked_bytes(plan, first_name, &combined))
        })
    }

    fn upload_raw(&mut self, plan: ArenaSlicePlan, name: &str) -> CudaDeviceRegion {
        self.record_upload(|uploader| {
            read_tensor_bytes(uploader.checkpoint, name)
                .and_then(|bytes| uploader.upload_checked_bytes(plan, name, &bytes))
        })
    }
}

#[derive(Clone, Copy)]
enum PlannedBf16Matrix {
    Uncompressed(ArenaSlicePlan),
    Dfloat11 { expected_bytes: usize },
}

struct LayerDfloat11Batch {
    base_index: usize,
    raw_matrices: Vec<Vec<u8>>,
}

#[derive(Clone, Copy)]
enum PendingStaticBf16 {
    Uncompressed(CudaDeviceRegion),
    Dfloat11(usize),
}

struct PendingGdnWeights {
    decay_rates_f64: CudaDeviceRegion,
    dt_biases_f64: CudaDeviceRegion,
    conv1d_f32: CudaDeviceRegion,
    in_proj_qkv_gate_decay_beta: PendingStaticBf16,
    norm_f32: CudaDeviceRegion,
    out_proj: PendingStaticBf16,
}

struct PendingQsaWeights {
    in_proj_qkv_indexer: PendingStaticBf16,
    o_proj: PendingStaticBf16,
    q_norm: CudaDeviceRegion,
    k_norm: CudaDeviceRegion,
    indexer_q_norm: CudaDeviceRegion,
    indexer_k_norm: CudaDeviceRegion,
}

struct PendingPleWeights {
    conv1d: CudaDeviceRegion,
    key_value_proj: PendingStaticBf16,
    norm_conv: CudaDeviceRegion,
    norm_key: CudaDeviceRegion,
    norm_query: CudaDeviceRegion,
}

struct PendingMoeWeights {
    router_and_shared_gate_up_proj: PendingStaticBf16,
    shared_expert_down_proj: PendingStaticBf16,
    shared_expert_gate: CudaDeviceRegion,
    routed: RoutedExpertWeights,
}

enum PendingAttentionWeights {
    Gdn {
        gdn_layer_index: usize,
        weights: PendingGdnWeights,
    },
    Qsa {
        qsa_layer_index: usize,
        weights: PendingQsaWeights,
    },
}

struct PendingLayerWeights {
    attn_hc: HyperConnectionWeights,
    attention: PendingAttentionWeights,
    mlp_hc: HyperConnectionWeights,
    moe: PendingMoeWeights,
    ple: Option<PendingPleWeights>,
}

struct PendingLmHeadSlice {
    range: LmHeadSliceRange,
    matrix_index: usize,
}

enum PendingLmHead {
    Uncompressed(CudaDeviceRegion),
    Dfloat11Sliced(Vec<PendingLmHeadSlice>),
}

struct PendingUploadedLmHead {
    lm_head: PendingLmHead,
    mtp_draft_lm_head: Option<Nvfp4DenseWeight>,
}

struct UploadedEmbedTokens {
    embed_tokens_host: Option<CudaMappedPinnedHostAllocation>,
    embed_tokens: CudaDeviceRegion,
}

#[derive(Clone, Copy)]
struct PlannedHyperMix {
    hc_norm: ArenaSlicePlan,
    input_mix_down: ArenaSlicePlan,
    input_mix_up: ArenaSlicePlan,
}

struct PlannedHyper {
    mix: PlannedHyperMix,
    block_inject: ArenaSlicePlan,
}

#[derive(Clone, Copy)]
struct PlannedGdn {
    decay_rates_f64: ArenaSlicePlan,
    dt_biases_f64: ArenaSlicePlan,
    conv1d_f32: ArenaSlicePlan,
    in_proj_qkv_gate_decay_beta: PlannedBf16Matrix,
    norm_f32: ArenaSlicePlan,
    out_proj: PlannedBf16Matrix,
}

#[derive(Clone, Copy)]
struct PlannedQsa {
    in_proj_qkv_indexer: PlannedBf16Matrix,
    o_proj: PlannedBf16Matrix,
    q_norm: ArenaSlicePlan,
    k_norm: ArenaSlicePlan,
    indexer_q_norm: ArenaSlicePlan,
    indexer_k_norm: ArenaSlicePlan,
}

#[derive(Clone, Copy)]
struct PlannedMtpQsa {
    in_proj_qkv: ArenaSlicePlan,
    o_proj: ArenaSlicePlan,
    q_norm: ArenaSlicePlan,
    k_norm: ArenaSlicePlan,
}

#[derive(Clone, Copy)]
struct PlannedPle {
    conv1d: ArenaSlicePlan,
    key_value_proj: PlannedBf16Matrix,
    norm_conv: ArenaSlicePlan,
    norm_key: ArenaSlicePlan,
    norm_query: ArenaSlicePlan,
}

#[derive(Clone, Copy)]
struct PlannedNvfp4Routed {
    gate_up_packed: ArenaSlicePlan,
    gate_up_block_scales: ArenaSlicePlan,
    gate_up_shared_input_global_scale: ArenaSlicePlan,
    gate_up_accumulator_scales: ArenaSlicePlan,
    down_packed: ArenaSlicePlan,
    down_block_scales: ArenaSlicePlan,
    down_input_global_scales: ArenaSlicePlan,
    down_accumulator_scales: ArenaSlicePlan,
}

#[derive(Clone, Copy)]
enum PlannedRouted {
    Nvfp4(PlannedNvfp4Routed),
    Bf16 {
        gate_up_proj: ArenaSlicePlan,
        down_proj: ArenaSlicePlan,
    },
}

struct PlannedMoe {
    router_and_shared_gate_up_proj: PlannedBf16Matrix,
    shared_expert_down_proj: PlannedBf16Matrix,
    shared_expert_gate: ArenaSlicePlan,
    routed: PlannedRouted,
}

enum PlannedAttention {
    Gdn {
        gdn_layer_index: usize,
        plan: PlannedGdn,
    },
    Qsa {
        qsa_layer_index: usize,
        plan: PlannedQsa,
    },
}

struct PlannedLayer {
    attn_hc: PlannedHyper,
    attention: PlannedAttention,
    mlp_hc: PlannedHyper,
    moe: PlannedMoe,
    ple: Option<PlannedPle>,
}

struct PlannedMtp {
    pre_fc_norm_embedding: ArenaSlicePlan,
    pre_fc_norm_hidden: ArenaSlicePlan,
    fc_embedding: ArenaSlicePlan,
    fc_hidden: ArenaSlicePlan,
    attn_hc: PlannedHyper,
    qsa: PlannedMtpQsa,
    mlp_hc: PlannedHyper,
    moe: PlannedMoe,
    final_hc_mixer: PlannedHyperMix,
}

#[derive(Clone, Copy)]
struct PlannedNvfp4DenseWeight {
    packed_rows: ArenaSlicePlan,
    block_scale_rows: ArenaSlicePlan,
    input_global_scale: ArenaSlicePlan,
    accumulator_scale: ArenaSlicePlan,
    row_bytes: Nvfp4RowBytes,
}

struct PlannedWeights {
    total_bytes: usize,
    embed_tokens: Option<ArenaSlicePlan>,
    lm_head: PlannedBf16Matrix,
    mtp_draft_lm_head: Option<PlannedNvfp4DenseWeight>,
    final_hc_mixer: PlannedHyperMix,
    rotary_inv_freq_f32: ArenaSlicePlan,
    layers: Vec<PlannedLayer>,
    mtp: PlannedMtp,
}

struct UploadedWeights {
    dfloat11_allocation: Option<CudaDeviceAllocation>,
    embed_tokens_host: Option<CudaMappedPinnedHostAllocation>,
    embed_tokens: CudaDeviceRegion,
    lm_head: LmHeadWeight,
    mtp_draft_lm_head: Option<Nvfp4DenseWeight>,
    final_hc_mixer: HyperConnectionMixWeights,
    rotary_inv_freq_f32: CudaDeviceRegion,
    layers: Vec<DecoderLayerWeights>,
    mtp: MtpLayerWeights,
}

struct Nvfp4LayerScales {
    shared_gate_up_input_scale: f32,
    gate_up_acc_bytes: Vec<u8>,
    down_input_scale_bytes: Vec<u8>,
    down_acc_scale_bytes: Vec<u8>,
}

struct Nvfp4ExpertStagingSlices<'slice> {
    gate_up_packed: &'slice mut [u8],
    gate_up_block_scales: &'slice mut [u8],
    down_packed: &'slice mut [u8],
    down_block_scales: &'slice mut [u8],
}

struct Nvfp4ExpertStagingBuffers {
    gate_up_packed: Vec<u8>,
    gate_up_block_scales: Vec<u8>,
    down_packed: Vec<u8>,
    down_block_scales: Vec<u8>,
    gu_packed_stride: usize,
    gu_scale_stride: usize,
    down_packed_stride: usize,
    down_scale_stride: usize,
}

impl Nvfp4ExpertStagingBuffers {
    fn new(
        &Nvfp4ExpertUploadBuffers {
            gate_up_packed,
            gate_up_block_scales,
            down_packed,
            down_block_scales,
        }: &Nvfp4ExpertUploadBuffers,
        experts: usize,
    ) -> Self {
        Self {
            gate_up_packed: vec![0_u8; gate_up_packed.byte_count],
            gate_up_block_scales: vec![0_u8; gate_up_block_scales.byte_count],
            down_packed: vec![0_u8; down_packed.byte_count],
            down_block_scales: vec![0_u8; down_block_scales.byte_count],
            gu_packed_stride: gate_up_packed.byte_count.checked_div(experts).unwrap_or(0),
            gu_scale_stride: gate_up_block_scales
                .byte_count
                .checked_div(experts)
                .unwrap_or(0),
            down_packed_stride: down_packed.byte_count.checked_div(experts).unwrap_or(0),
            down_scale_stride: down_block_scales
                .byte_count
                .checked_div(experts)
                .unwrap_or(0),
        }
    }
}

struct Nvfp4ExpertUploadBuffers {
    gate_up_packed: CudaDeviceRegion,
    gate_up_block_scales: CudaDeviceRegion,
    down_packed: CudaDeviceRegion,
    down_block_scales: CudaDeviceRegion,
}

struct Nvfp4ExpertScaleSummary {
    shared_gate_up_input_scale: f32,
    gate_w2_scale: f32,
    up_w2_scale: f32,
    down_input_scale_bytes: [u8; 8],
    down_acc_scale_bytes: [u8; 4],
}

/// Static GPU (and optional mapped-pinned-host embedding / `DFloat11` compressed) weight container.
#[derive(Debug)]
pub struct Qwen4DeviceWeights {
    allocation: CudaDeviceAllocation,
    dfloat11_allocation: Option<CudaDeviceAllocation>,
    embed_tokens_host: Option<CudaMappedPinnedHostAllocation>,
    pub embed_tokens: CudaDeviceRegion,
    pub lm_head: LmHeadWeight,
    pub mtp_draft_lm_head: Option<Nvfp4DenseWeight>,
    pub final_hc_mixer: HyperConnectionMixWeights,
    pub rotary_inv_freq_f32: CudaDeviceRegion,
    pub layers: Vec<DecoderLayerWeights>,
    pub mtp: MtpLayerWeights,
}

impl Qwen4DeviceWeights {
    pub fn load_from_checkpoint(
        kernels: &KernelFamilies,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        dimensions: &Qwen4ModelDimensions,
        precision: Qwen4CheckpointPrecision,
        embedding_placement: EmbeddingPlacement,
        weight_compression: WeightCompression,
    ) -> Result<Self, Qwen4CudaBackendError> {
        let device = kernels.device();
        plan_weights(
            dimensions,
            precision,
            embedding_placement,
            weight_compression,
        )
        .and_then(|planned| {
            device
                .allocate_memory(planned.total_bytes)
                .map_err(Qwen4CudaBackendError::CudaDriver)
                .and_then(|allocation| {
                    match upload_planned_weights(
                        kernels,
                        checkpoint,
                        dimensions,
                        &planned,
                        &allocation.region,
                    ) {
                        Ok(UploadedWeights {
                            dfloat11_allocation,
                            embed_tokens_host,
                            embed_tokens,
                            lm_head,
                            mtp_draft_lm_head,
                            final_hc_mixer,
                            rotary_inv_freq_f32,
                            layers,
                            mtp,
                        }) => Ok(Self {
                            allocation,
                            dfloat11_allocation,
                            embed_tokens_host,
                            embed_tokens,
                            lm_head,
                            mtp_draft_lm_head,
                            final_hc_mixer,
                            rotary_inv_freq_f32,
                            layers,
                            mtp,
                        }),
                        Err(error) => {
                            let _: Result<(), _> = device.free_memory(allocation);
                            Err(error)
                        }
                    }
                })
        })
    }

    pub const fn byte_count(&self) -> u64 {
        let dfloat11_bytes = match &self.dfloat11_allocation {
            Some(alloc) => alloc.region.byte_count as u64,
            None => 0,
        };
        (self.allocation.region.byte_count as u64).saturating_add(dfloat11_bytes)
    }

    pub fn free(self, device: &CudaDevice) -> Result<(), Qwen4CudaBackendError> {
        let host_res = self
            .embed_tokens_host
            .map_or(Ok(()), |host_alloc| host_alloc.free(device));
        let dfloat11_res = self
            .dfloat11_allocation
            .map_or(Ok(()), |alloc| device.free_memory(alloc));
        let main_res = device.free_memory(self.allocation);
        host_res
            .and(dfloat11_res)
            .and(main_res)
            .map_err(Qwen4CudaBackendError::CudaDriver)
    }

    pub fn host_pinned_byte_count(&self) -> u64 {
        self.embed_tokens_host
            .as_ref()
            .map_or(0, |host| host.byte_count() as u64)
    }

    pub fn qwen4_35b_a3b_nvfp4_byte_count() -> Result<u64, Qwen4CudaBackendError> {
        plan_weights(
            &Qwen4ModelDimensions::qwen4_35b_a3b(),
            Qwen4CheckpointPrecision::Nvfp4Mixed,
            EmbeddingPlacement::Device,
            WeightCompression::None,
        )
        .map(|PlannedWeights { total_bytes, .. }| total_bytes as u64)
    }
}
