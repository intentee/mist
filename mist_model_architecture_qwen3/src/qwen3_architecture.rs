use mist_transformer_decoder_tensor_inventory::attention_heads_layout::AttentionHeadsLayout;
use mist_transformer_decoder_tensor_inventory::attention_layout::AttentionLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layer_layout::DecoderLayerLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension::DecoderLayoutDimension;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension_value::DecoderLayoutDimensionValue;
use mist_transformer_decoder_tensor_inventory::decoder_stack_layout::DecoderStackLayout;
use mist_transformer_decoder_tensor_inventory::embedding_layout::EmbeddingLayout;
use mist_transformer_decoder_tensor_inventory::full_attention_layout::FullAttentionLayout;
use mist_transformer_decoder_tensor_inventory::kv_cache_scale_tensors::KvCacheScaleTensors;
use mist_transformer_decoder_tensor_inventory::layout_with_schema_entries::LayoutWithSchemaEntries;
use mist_transformer_decoder_tensor_inventory::lm_head_layout::LmHeadLayout;
use mist_transformer_decoder_tensor_inventory::mlp_layout::MlpLayout;
use mist_transformer_decoder_tensor_inventory::projection_adaptation::ProjectionAdaptation;
use mist_transformer_decoder_tensor_inventory::projection_input_width::ProjectionInputWidth;
use mist_transformer_decoder_tensor_inventory::projection_layout::ProjectionLayout;
use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;
use mist_transformer_decoder_tensor_inventory::projection_weights::ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::rms_norm_layout::RmsNormLayout;
use mist_transformer_decoder_tensor_inventory::rms_norm_weight_form::RmsNormWeightForm;
use mist_transformer_decoder_tensor_inventory::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;
use mist_transformer_decoder_tensor_inventory::swiglu_mlp_layout::SwigluMlpLayout;
use mist_transformer_decoder_tensor_inventory::unquantized_projection_weights::UnquantizedProjectionWeights;

use mist_dtype::dtype::Dtype;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::qwen3_architecture_error::Qwen3ArchitectureError;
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
    /// # Errors
    ///
    /// Returns the [`Qwen3ArchitectureError`] of an invalid decoder layout: a dimension zero or past its integer type, or query heads that do not group evenly.
    pub fn decoder_layout_and_tensor_schemas(
        &self,
    ) -> Result<DecoderLayoutAndTensorSchemas, Qwen3ArchitectureError> {
        let Qwen3CheckpointWeightDtypes {
            embedding, norms, ..
        } = self.checkpoint_weight_dtypes;

        self.decoder_shapes().map(|shapes| {
            let embedding_tensor_name = Qwen3TensorName::EmbedTokens.checkpoint_name();
            let final_norm_tensor_name = Qwen3TensorName::Norm.checkpoint_name();
            let mut consumed_entries = vec![TensorSchemaEntry::new(
                embedding_tensor_name.clone(),
                vec![
                    u64::from(shapes.embedding_row_count.get()),
                    u64::from(shapes.hidden_width.get()),
                ],
                embedding.dtype(),
            )];
            let layers = (0..self.layer_count)
                .map(|layer_index| {
                    let LayoutWithSchemaEntries {
                        layout,
                        schema_entries,
                    } = self.decoder_layer(&shapes, layer_index);

                    consumed_entries.extend(schema_entries);

                    layout
                })
                .collect();

            consumed_entries.push(TensorSchemaEntry::new(
                final_norm_tensor_name.clone(),
                vec![u64::from(shapes.hidden_width.get())],
                norms,
            ));

            DecoderLayoutAndTensorSchemas {
                decoder_layout: DecoderLayout {
                    embedding: EmbeddingLayout {
                        tensor_name: embedding_tensor_name,
                        row_count: shapes.embedding_row_count,
                        width: shapes.hidden_width,
                        dtype: embedding,
                    },
                    attention: AttentionLayout {
                        heads: shapes.attention_heads,
                        rotary_position_embedding: shapes.rotary_position_embedding,
                        kv_cache_dtype: self.kv_cache_dtype.safetensors_dtype(),
                    },
                    layers: DecoderStackLayout::FullAttention(layers),
                    final_norm: self.rms_norm_layout(final_norm_tensor_name),
                    lm_head: LmHeadLayout::TiedToEmbedding,
                },
                tensor_schemas: ConsumedAndIgnoredTensorSchemas {
                    consumed: TensorSchema {
                        entries: consumed_entries,
                    },
                    ignored: TensorSchema {
                        entries: Vec::new(),
                    },
                },
            }
        })
    }

    /// One key and one value per layer and token.
    ///
    /// # Errors
    ///
    /// Returns the [`Qwen3ArchitectureError`] of a key or value width, layer count, element count or byte count past u64.
    pub fn kv_cache_bytes_per_token(&self) -> Result<u64, Qwen3ArchitectureError> {
        u64::try_from(self.layer_count)
            .ok()
            .ok_or(Qwen3ArchitectureError::LayerCountPastU64)
            .and_then(|layer_count| {
                self.attention
                    .key_or_value_width()
                    .and_then(|key_or_value_width| {
                        layer_count
                            .checked_mul(key_or_value_width)
                            .and_then(|elements| elements.checked_mul(2))
                            .ok_or(Qwen3ArchitectureError::KvCacheElementsPerTokenPastU64)
                    })
            })
            .and_then(|elements| {
                self.kv_cache_dtype
                    .checked_storage_bytes(elements)
                    .ok_or(Qwen3ArchitectureError::KvCacheBytesPerTokenPastU64)
            })
    }

    fn decoder_layer(
        &self,
        &Qwen3DecoderShapes {
            hidden_width,
            mlp_expansion,
            mlp_contraction,
            attention_query,
            attention_key_or_value,
            attention_output,
            attention_heads,
            ..
        }: &Qwen3DecoderShapes,
        layer_index: usize,
    ) -> LayoutWithSchemaEntries<DecoderLayerLayout<FullAttentionLayout>> {
        let mut schema_entries = Vec::new();
        let mut layer_tensor_name = |tensor, shape| {
            let tensor_name = Qwen3TensorName::Layer {
                layer_index,
                tensor,
            }
            .checkpoint_name();

            schema_entries.push(TensorSchemaEntry::new(
                tensor_name.clone(),
                shape,
                self.checkpoint_weight_dtypes.layer_tensor_dtype(tensor),
            ));

            tensor_name
        };
        let weight_shape = |ProjectionShape {
                                input_width,
                                output_width,
                                ..
                            }: ProjectionShape| {
            vec![
                u64::from(output_width.get()),
                u64::from(input_width.columns().get()),
            ]
        };
        let hidden = vec![u64::from(hidden_width.get())];
        let head_dimension = vec![u64::from(attention_heads.head_dimension.get())];
        let input_norm = layer_tensor_name(Qwen3LayerTensor::InputLayernorm, hidden.clone());
        let post_attention_norm =
            layer_tensor_name(Qwen3LayerTensor::PostAttentionLayernorm, hidden);
        let gate = layer_tensor_name(Qwen3LayerTensor::MlpGateProj, weight_shape(mlp_expansion));
        let up = layer_tensor_name(Qwen3LayerTensor::MlpUpProj, weight_shape(mlp_expansion));
        let down = layer_tensor_name(Qwen3LayerTensor::MlpDownProj, weight_shape(mlp_contraction));
        let query = layer_tensor_name(
            Qwen3LayerTensor::SelfAttnQProj,
            weight_shape(attention_query),
        );
        let key = layer_tensor_name(
            Qwen3LayerTensor::SelfAttnKProj,
            weight_shape(attention_key_or_value),
        );
        let value = layer_tensor_name(
            Qwen3LayerTensor::SelfAttnVProj,
            weight_shape(attention_key_or_value),
        );
        let output = layer_tensor_name(
            Qwen3LayerTensor::SelfAttnOProj,
            weight_shape(attention_output),
        );
        let query_norm = layer_tensor_name(Qwen3LayerTensor::SelfAttnQNorm, head_dimension.clone());
        let key_norm = layer_tensor_name(Qwen3LayerTensor::SelfAttnKNorm, head_dimension);
        let projection = |tensor_name, shape| ProjectionLayout {
            weights: ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                tensor_name,
                adaptation: ProjectionAdaptation::Unadapted,
            }),
            shape,
        };

        LayoutWithSchemaEntries {
            layout: DecoderLayerLayout {
                input_norm: self.rms_norm_layout(input_norm),
                token_mixer: FullAttentionLayout {
                    query_projection: projection(query, attention_query),
                    key_projection: projection(key, attention_key_or_value),
                    value_projection: projection(value, attention_key_or_value),
                    output_projection: projection(output, attention_output),
                    query_norm: self.rms_norm_layout(query_norm),
                    key_norm: self.rms_norm_layout(key_norm),
                    kv_cache_scale_tensors: KvCacheScaleTensors::Absent,
                },
                post_attention_norm: self.rms_norm_layout(post_attention_norm),
                mlp: MlpLayout::Swiglu(SwigluMlpLayout {
                    gate: projection(gate, mlp_expansion),
                    up: projection(up, mlp_expansion),
                    down: projection(down, mlp_contraction),
                }),
            },
            schema_entries,
        }
    }

    fn decoder_shapes(&self) -> Result<Qwen3DecoderShapes, Qwen3ArchitectureError> {
        let attention = self.attention;

        attention
            .query_width()
            .and_then(|query_width| {
                attention
                    .key_or_value_width()
                    .and_then(|key_or_value_width| {
                        DecoderLayoutDimensionValue::non_zero_u32s([
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::EmbeddingRows,
                                value: self.embedding_rows,
                            },
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::HiddenWidth,
                                value: self.hidden_size,
                            },
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::IntermediateWidth,
                                value: self.intermediate_size,
                            },
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::QueryHeads,
                                value: attention.query_heads,
                            },
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::KeyValueHeads,
                                value: attention.key_value_heads,
                            },
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::HeadDimension,
                                value: attention.head_dimension,
                            },
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::QueryWidth,
                                value: query_width,
                            },
                            DecoderLayoutDimensionValue {
                                dimension: DecoderLayoutDimension::KeyOrValueWidth,
                                value: key_or_value_width,
                            },
                        ])
                        .map_err(Qwen3ArchitectureError::DecoderLayoutInvalid)
                    })
            })
            .and_then(
                |[
                    embedding_row_count,
                    hidden_width,
                    intermediate_width,
                    query_head_count,
                    key_value_head_count,
                    head_dimension,
                    query_width,
                    key_or_value_width,
                ]| {
                    let hidden = ProjectionInputWidth::of_columns(hidden_width);
                    AttentionHeadsLayout::evenly_grouped(
                        query_head_count,
                        key_value_head_count,
                        head_dimension,
                    )
                    .map_err(Qwen3ArchitectureError::DecoderLayoutInvalid)
                    .map(|attention_heads| Qwen3DecoderShapes {
                        embedding_row_count,
                        hidden_width,
                        mlp_expansion: ProjectionShape {
                            input_width: hidden,
                            output_width: intermediate_width,
                        },
                        mlp_contraction: ProjectionShape {
                            input_width: ProjectionInputWidth::of_columns(intermediate_width),
                            output_width: hidden_width,
                        },
                        attention_query: ProjectionShape {
                            input_width: hidden,
                            output_width: query_width,
                        },
                        attention_key_or_value: ProjectionShape {
                            input_width: hidden,
                            output_width: key_or_value_width,
                        },
                        attention_output: ProjectionShape {
                            input_width: ProjectionInputWidth::of_columns(query_width),
                            output_width: hidden_width,
                        },
                        attention_heads,
                        rotary_position_embedding: RotaryPositionEmbeddingLayout {
                            base: attention.rotary_position_embedding_base,
                            rotated_dimensions_per_head: head_dimension,
                        },
                    })
                },
            )
    }

    const fn rms_norm_layout(&self, weight_tensor_name: String) -> RmsNormLayout {
        RmsNormLayout {
            weight_tensor_name,
            weight_form: RmsNormWeightForm::Scale,
            epsilon: self.rms_norm_epsilon,
        }
    }
}
