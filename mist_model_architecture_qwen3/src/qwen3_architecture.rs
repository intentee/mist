use std::iter;

use mist_decoder_layout::attention_heads_layout::AttentionHeadsLayout;
use mist_decoder_layout::attention_layout::AttentionLayout;
use mist_decoder_layout::checked_layout_dimensions::checked_layout_dimensions;
use mist_decoder_layout::decoder_layer_layout::DecoderLayerLayout;
use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_decoder_layout::decoder_stack_layout::DecoderStackLayout;
use mist_decoder_layout::embedding_layout::EmbeddingLayout;
use mist_decoder_layout::full_attention_layout::FullAttentionLayout;
use mist_decoder_layout::kv_cache_scale_tensors::KvCacheScaleTensors;
use mist_decoder_layout::lm_head_layout::LmHeadLayout;
use mist_decoder_layout::mlp_layout::MlpLayout;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_decoder_layout::projection_shape::ProjectionShape;
use mist_decoder_layout::projection_weights::ProjectionWeights;
use mist_decoder_layout::rms_norm_layout::RmsNormLayout;
use mist_decoder_layout::rms_norm_weight_form::RmsNormWeightForm;
use mist_decoder_layout::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;
use mist_decoder_layout::swiglu_mlp_layout::SwigluMlpLayout;
use mist_decoder_layout::unquantized_projection_weights::UnquantizedProjectionWeights;

use mist_dtype::dtype::Dtype;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::qwen3_attention::Qwen3Attention;
use crate::qwen3_checkpoint_weight_dtypes::Qwen3CheckpointWeightDtypes;
use crate::qwen3_decoder_shapes::Qwen3DecoderShapes;
use crate::qwen3_layer_tensor::Qwen3LayerTensor;
use crate::qwen3_tensor_name::Qwen3TensorName;

#[derive(Clone, Copy, Debug)]
pub struct Qwen3Architecture {
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub embedding_rows: u64,
    pub layer_count: usize,
    pub rms_norm_epsilon: f64,
    pub attention: Qwen3Attention,
    pub checkpoint_weight_dtypes: Qwen3CheckpointWeightDtypes,
    pub kv_cache_dtype: &'static dyn Dtype,
}

impl Qwen3Architecture {
    fn decoder_layer_layout(
        &self,
        &Qwen3DecoderShapes {
            mlp_expansion,
            mlp_contraction,
            attention_query,
            attention_key_or_value,
            attention_output,
            ..
        }: &Qwen3DecoderShapes,
        layer_index: usize,
    ) -> DecoderLayerLayout<FullAttentionLayout> {
        let projection = |tensor, shape| ProjectionLayout {
            weights: ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                tensor_name: Qwen3TensorName::Layer {
                    layer_index,
                    tensor,
                }
                .checkpoint_name(),
                adaptation: ProjectionAdaptation::Unadapted,
            }),
            shape,
        };
        let norm = |tensor| {
            self.rms_norm_layout(Qwen3TensorName::Layer {
                layer_index,
                tensor,
            })
        };

        DecoderLayerLayout {
            input_norm: norm(Qwen3LayerTensor::InputLayernorm),
            token_mixer: FullAttentionLayout {
                query_projection: projection(Qwen3LayerTensor::SelfAttnQProj, attention_query),
                key_projection: projection(Qwen3LayerTensor::SelfAttnKProj, attention_key_or_value),
                value_projection: projection(
                    Qwen3LayerTensor::SelfAttnVProj,
                    attention_key_or_value,
                ),
                output_projection: projection(Qwen3LayerTensor::SelfAttnOProj, attention_output),
                query_norm: norm(Qwen3LayerTensor::SelfAttnQNorm),
                key_norm: norm(Qwen3LayerTensor::SelfAttnKNorm),
                kv_cache_scale_tensors: KvCacheScaleTensors::Absent,
            },
            post_attention_norm: norm(Qwen3LayerTensor::PostAttentionLayernorm),
            mlp: MlpLayout::Swiglu(SwigluMlpLayout {
                gate: projection(Qwen3LayerTensor::MlpGateProj, mlp_expansion),
                up: projection(Qwen3LayerTensor::MlpUpProj, mlp_expansion),
                down: projection(Qwen3LayerTensor::MlpDownProj, mlp_contraction),
            }),
        }
    }

    fn layer_schema_entries(
        &self,
        layer_index: usize,
        query_width: u64,
        key_or_value_width: u64,
    ) -> [TensorSchemaEntry; 11] {
        let hidden = self.hidden_size;
        let intermediate = self.intermediate_size;
        let head_dimension = self.attention.head_dimension;
        let layer_entry = |tensor, shape| {
            TensorSchemaEntry::new(
                Qwen3TensorName::Layer {
                    layer_index,
                    tensor,
                }
                .checkpoint_name(),
                shape,
                self.checkpoint_weight_dtypes.layer_tensor_dtype(tensor),
            )
        };

        [
            layer_entry(Qwen3LayerTensor::InputLayernorm, vec![hidden]),
            layer_entry(Qwen3LayerTensor::PostAttentionLayernorm, vec![hidden]),
            layer_entry(Qwen3LayerTensor::MlpGateProj, vec![intermediate, hidden]),
            layer_entry(Qwen3LayerTensor::MlpUpProj, vec![intermediate, hidden]),
            layer_entry(Qwen3LayerTensor::MlpDownProj, vec![hidden, intermediate]),
            layer_entry(Qwen3LayerTensor::SelfAttnQProj, vec![query_width, hidden]),
            layer_entry(
                Qwen3LayerTensor::SelfAttnKProj,
                vec![key_or_value_width, hidden],
            ),
            layer_entry(
                Qwen3LayerTensor::SelfAttnVProj,
                vec![key_or_value_width, hidden],
            ),
            layer_entry(Qwen3LayerTensor::SelfAttnOProj, vec![hidden, query_width]),
            layer_entry(Qwen3LayerTensor::SelfAttnQNorm, vec![head_dimension]),
            layer_entry(Qwen3LayerTensor::SelfAttnKNorm, vec![head_dimension]),
        ]
    }

    fn rms_norm_layout(&self, weight_tensor_name: Qwen3TensorName) -> RmsNormLayout {
        RmsNormLayout {
            weight_tensor_name: weight_tensor_name.checkpoint_name(),
            weight_form: RmsNormWeightForm::Scale,
            epsilon: self.rms_norm_epsilon,
        }
    }
}

impl CheckpointTensorSchemas for Qwen3Architecture {
    fn checked_consumed_tensor_schema(&self) -> Option<TensorSchema> {
        let hidden = self.hidden_size;
        let Qwen3CheckpointWeightDtypes {
            embedding, norms, ..
        } = self.checkpoint_weight_dtypes;

        self.attention
            .checked_query_width()
            .zip(self.attention.checked_key_or_value_width())
            .map(|(query_width, key_or_value_width)| TensorSchema {
                entries: iter::once(TensorSchemaEntry::new(
                    Qwen3TensorName::EmbedTokens.checkpoint_name(),
                    vec![self.embedding_rows, hidden],
                    embedding.dtype(),
                ))
                .chain((0..self.layer_count).flat_map(|layer_index| {
                    self.layer_schema_entries(layer_index, query_width, key_or_value_width)
                }))
                .chain(iter::once(TensorSchemaEntry::new(
                    Qwen3TensorName::Norm.checkpoint_name(),
                    vec![hidden],
                    norms,
                )))
                .collect(),
            })
    }

    fn checked_ignored_tensor_schema(&self) -> Option<TensorSchema> {
        Some(TensorSchema {
            entries: Vec::new(),
        })
    }
}

impl ModelArchitecture for Qwen3Architecture {
    fn checked_decoder_layout(&self) -> Option<DecoderLayout> {
        let attention = self.attention;

        checked_layout_dimensions([
            Some(self.embedding_rows),
            Some(self.hidden_size),
            Some(self.intermediate_size),
            attention.checked_query_width(),
            attention.checked_key_or_value_width(),
            Some(attention.query_heads),
            Some(attention.key_value_heads),
            Some(attention.head_dimension),
        ])
        .map(
            |[
                embedding_row_count,
                hidden_width,
                intermediate_width,
                query_width,
                key_or_value_width,
                query_head_count,
                key_value_head_count,
                head_dimension,
            ]| Qwen3DecoderShapes {
                embedding_row_count,
                hidden_width,
                mlp_expansion: ProjectionShape {
                    input_width: hidden_width,
                    output_width: intermediate_width,
                },
                mlp_contraction: ProjectionShape {
                    input_width: intermediate_width,
                    output_width: hidden_width,
                },
                attention_query: ProjectionShape {
                    input_width: hidden_width,
                    output_width: query_width,
                },
                attention_key_or_value: ProjectionShape {
                    input_width: hidden_width,
                    output_width: key_or_value_width,
                },
                attention_output: ProjectionShape {
                    input_width: query_width,
                    output_width: hidden_width,
                },
                attention_heads: AttentionHeadsLayout {
                    query_head_count,
                    key_value_head_count,
                    head_dimension,
                },
                rotary_position_embedding: RotaryPositionEmbeddingLayout {
                    base: attention.rotary_position_embedding_base,
                    rotated_dimensions_per_head: head_dimension,
                },
            },
        )
        .filter(
            |Qwen3DecoderShapes {
                 attention_heads, ..
             }| attention_heads.groups_query_heads_evenly(),
        )
        .map(|shapes| DecoderLayout {
            embedding: EmbeddingLayout {
                tensor_name: Qwen3TensorName::EmbedTokens.checkpoint_name(),
                row_count: shapes.embedding_row_count,
                width: shapes.hidden_width,
                dtype: self.checkpoint_weight_dtypes.embedding,
            },
            attention: AttentionLayout {
                heads: shapes.attention_heads,
                rotary_position_embedding: shapes.rotary_position_embedding,
                kv_cache_dtype: self.kv_cache_dtype.safetensors_dtype(),
            },
            layers: DecoderStackLayout::FullAttention(
                (0..self.layer_count)
                    .map(|layer_index| self.decoder_layer_layout(&shapes, layer_index))
                    .collect(),
            ),
            final_norm: self.rms_norm_layout(Qwen3TensorName::Norm),
            lm_head: LmHeadLayout::TiedToEmbedding,
        })
    }

    /// One key and one value per layer and token.
    fn checked_kv_cache_bytes_per_token(&self) -> Option<u64> {
        u64::try_from(self.layer_count)
            .ok()
            .zip(self.attention.checked_key_or_value_width())
            .and_then(|(layer_count, key_or_value_width)| {
                layer_count.checked_mul(key_or_value_width)
            })
            .and_then(|elements| elements.checked_mul(2))
            .and_then(|elements| self.kv_cache_dtype.checked_storage_bytes(elements))
    }

    fn checked_recurrent_state_bytes_per_sequence(&self) -> Option<u64> {
        Some(0)
    }
}
