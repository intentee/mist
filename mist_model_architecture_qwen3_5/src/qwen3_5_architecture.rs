use std::num::NonZeroU32;

use mist_transformer_decoder_tensor_inventory::attention_layout::AttentionLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layer_layout::DecoderLayerLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension::DecoderLayoutDimension;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension_value::DecoderLayoutDimensionValue;
use mist_transformer_decoder_tensor_inventory::decoder_stack_layout::DecoderStackLayout;
use mist_transformer_decoder_tensor_inventory::embedding_layout::EmbeddingLayout;
use mist_transformer_decoder_tensor_inventory::full_attention_layout::FullAttentionLayout;
use mist_transformer_decoder_tensor_inventory::gated_delta_net_layout::GatedDeltaNetLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_stack_layout::HybridStackLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_token_mixer_layout::HybridTokenMixerLayout;
use mist_transformer_decoder_tensor_inventory::kv_cache_scale_tensors::KvCacheScaleTensors;
use mist_transformer_decoder_tensor_inventory::layout_with_schema_entries::LayoutWithSchemaEntries;
use mist_transformer_decoder_tensor_inventory::lm_head_layout::LmHeadLayout;
use mist_transformer_decoder_tensor_inventory::mlp_layout::MlpLayout;
use mist_transformer_decoder_tensor_inventory::projection_adaptation::ProjectionAdaptation;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;
use mist_transformer_decoder_tensor_inventory::projection_input_width::ProjectionInputWidth;
use mist_transformer_decoder_tensor_inventory::projection_layout::ProjectionLayout;
use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;
use mist_transformer_decoder_tensor_inventory::rms_norm_layout::RmsNormLayout;
use mist_transformer_decoder_tensor_inventory::rms_norm_weight_form::RmsNormWeightForm;
use mist_transformer_decoder_tensor_inventory::shared_delta_net_layout::SharedDeltaNetLayout;

use mist_dtype::dtype::Dtype;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use crate::qwen3_5_attention_shapes::Qwen3_5AttentionShapes;
use crate::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use crate::qwen3_5_checkpoint_weight_dtypes::Qwen3_5CheckpointWeightDtypes;
use crate::qwen3_5_decoder_shapes::Qwen3_5DecoderShapes;
use crate::qwen3_5_delta_net_shapes::Qwen3_5DeltaNetShapes;
use crate::qwen3_5_full_attention::Qwen3_5FullAttention;
use crate::qwen3_5_kv_cache_format::Qwen3_5KvCacheFormat;
use crate::qwen3_5_layer_kind::Qwen3_5LayerKind;
use crate::qwen3_5_layer_layout::Qwen3_5LayerLayout;
use crate::qwen3_5_layer_modules::Qwen3_5LayerModules;
use crate::qwen3_5_layer_parameter::Qwen3_5LayerParameter;
use crate::qwen3_5_layer_stack::Qwen3_5LayerStack;
use crate::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use crate::qwen3_5_linear_attention::Qwen3_5LinearAttention;
use crate::qwen3_5_lm_head::Qwen3_5LmHead;
use crate::qwen3_5_mlp::Qwen3_5Mlp;
use crate::qwen3_5_multi_token_prediction::Qwen3_5MultiTokenPrediction;
use crate::qwen3_5_multi_token_prediction_tensor::Qwen3_5MultiTokenPredictionTensor;
use crate::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;
use crate::qwen3_5_quantity::Qwen3_5Quantity;
use crate::qwen3_5_recurrent_state_elements::Qwen3_5RecurrentStateElements;
use crate::qwen3_5_runtime_cache_dtypes::Qwen3_5RuntimeCacheDtypes;
use crate::qwen3_5_tensor_name::Qwen3_5TensorName;
use crate::qwen3_5_vision_encoder::Qwen3_5VisionEncoder;
use crate::qwen3_5_vision_encoder_block_tensor::Qwen3_5VisionEncoderBlockTensor;
use crate::qwen3_5_vision_encoder_tensor::Qwen3_5VisionEncoderTensor;

type ProjectionLayoutOf<'derivation> =
    dyn Fn(ProjectionFormat, Qwen3_5LayerTensor, ProjectionShape) -> ProjectionLayout + 'derivation;

#[derive(Clone, Copy, Debug)]
pub struct Qwen3_5Architecture {
    pub hidden_size: u64,
    pub mlp: Qwen3_5Mlp,
    pub embedding_rows: u64,
    pub lm_head: Qwen3_5LmHead,
    pub rms_norm_epsilon: f64,
    pub layer_layout: Qwen3_5LayerLayout,
    pub full_attention: Qwen3_5FullAttention,
    pub linear_attention: Qwen3_5LinearAttention,
    pub checkpoint_layout: Qwen3_5CheckpointLayout,
    pub checkpoint_weight_dtypes: Qwen3_5CheckpointWeightDtypes,
    pub runtime_cache_dtypes: Qwen3_5RuntimeCacheDtypes,
}

impl Qwen3_5Architecture {
    /// # Errors
    ///
    /// Returns the [`Qwen3_5ArchitectureError`] of an invalid decoder layout (a dimension zero or past its integer type, heads that do not group evenly, an NVFP4 projection input that is not whole blocks), of an NVFP4 expert input that is not whole blocks, of more experts per token than experts, or of a vision or multi-token-prediction quantity past u64.
    pub fn adapted_decoder_layout_and_tensor_schemas(
        &self,
        adaptation_of_projection: &dyn Fn(usize, Qwen3_5LayerTensor) -> ProjectionAdaptation,
    ) -> Result<DecoderLayoutAndTensorSchemas, Qwen3_5ArchitectureError> {
        let layer_kinds: Vec<Qwen3_5LayerKind> = self.layer_layout.layer_kinds().collect();

        self.decoder_shapes().and_then(|shapes| {
            self.layers_of_stack(
                &shapes,
                Qwen3_5LayerStack::LanguageModel,
                &layer_kinds,
                adaptation_of_projection,
            )
            .and_then(|layers| {
                self.ignored_tensor_schema(&shapes).map(|ignored| {
                    self.assembled_decoder_layout_and_tensor_schemas(&shapes, layers, ignored)
                })
            })
        })
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3_5ArchitectureError`] of an invalid decoder layout (a dimension zero or past its integer type, heads that do not group evenly, an NVFP4 projection input that is not whole blocks), of an NVFP4 expert input that is not whole blocks, of more experts per token than experts, or of a vision or multi-token-prediction quantity past u64.
    pub fn decoder_layout_and_tensor_schemas(
        &self,
    ) -> Result<DecoderLayoutAndTensorSchemas, Qwen3_5ArchitectureError> {
        self.adapted_decoder_layout_and_tensor_schemas(&|_layer_index, _tensor| {
            ProjectionAdaptation::Unadapted
        })
    }

    /// One key and one value per full-attention layer and token.
    ///
    /// # Errors
    ///
    /// Returns the [`Qwen3_5ArchitectureError`] of a key or value width past u64 or naming the quantity that overflows.
    pub fn kv_cache_bytes_per_token(&self) -> Result<u64, Qwen3_5ArchitectureError> {
        let kv_cache_elements_overflow = Qwen3_5ArchitectureError::QuantityPastU64 {
            quantity: Qwen3_5Quantity::KvCacheElementsPerToken,
        };

        self.layer_count_of_kind(Qwen3_5LayerKind::FullAttention)
            .and_then(|layers| {
                self.full_attention.key_or_value_width().and_then(|width| {
                    layers
                        .checked_mul(width)
                        .and_then(|elements| elements.checked_mul(2))
                        .ok_or(kv_cache_elements_overflow)
                })
            })
            .and_then(|elements| {
                self.runtime_cache_dtypes
                    .kv_cache
                    .cache_dtype()
                    .checked_storage_bytes(elements)
                    .ok_or(Qwen3_5ArchitectureError::QuantityPastU64 {
                        quantity: Qwen3_5Quantity::KvCacheBytesPerToken,
                    })
            })
    }

    /// # Errors
    ///
    /// Returns the [`Qwen3_5ArchitectureError`] of a convolution kernel size of zero or past u32, of a linear-attention width past u64, or naming the quantity that overflows.
    pub fn recurrent_state_bytes_per_sequence(&self) -> Result<u64, Qwen3_5ArchitectureError> {
        let linear = self.linear_attention;
        let Qwen3_5RuntimeCacheDtypes {
            convolution_state,
            delta_rule_state,
            ..
        } = self.runtime_cache_dtypes;

        self.layer_count_of_kind(Qwen3_5LayerKind::LinearAttention)
            .and_then(|layers| {
                linear
                    .recurrent_state_elements_per_sequence_per_layer()
                    .and_then(
                        |Qwen3_5RecurrentStateElements {
                             convolution_state: convolution_elements,
                             delta_rule_state: delta_rule_elements,
                         }| {
                            convolution_state
                                .checked_storage_bytes(convolution_elements)
                                .ok_or(Qwen3_5ArchitectureError::QuantityPastU64 {
                                    quantity: Qwen3_5Quantity::ConvolutionStateBytesPerLayer,
                                })
                                .and_then(|convolution_bytes| {
                                    delta_rule_state
                                        .checked_storage_bytes(delta_rule_elements)
                                        .ok_or(Qwen3_5ArchitectureError::QuantityPastU64 {
                                            quantity: Qwen3_5Quantity::DeltaRuleStateBytesPerLayer,
                                        })
                                        .and_then(|delta_rule_bytes| {
                                            convolution_bytes.checked_add(delta_rule_bytes).ok_or(
                                                Qwen3_5ArchitectureError::QuantityPastU64 {
                                                    quantity:
                                                        Qwen3_5Quantity::RecurrentStateBytesPerLayer,
                                                },
                                            )
                                        })
                                })
                        },
                    )
                    .and_then(|bytes_per_layer| {
                        layers.checked_mul(bytes_per_layer).ok_or(
                            Qwen3_5ArchitectureError::QuantityPastU64 {
                                quantity: Qwen3_5Quantity::RecurrentStateBytesPerSequence,
                            },
                        )
                    })
            })
    }

    fn assembled_decoder_layout_and_tensor_schemas(
        &self,
        &Qwen3_5DecoderShapes {
            embedding_row_count,
            hidden,
            attention,
            delta_net,
        }: &Qwen3_5DecoderShapes,
        layers: Vec<LayoutWithSchemaEntries<DecoderLayerLayout<HybridTokenMixerLayout>>>,
        ignored: TensorSchema,
    ) -> DecoderLayoutAndTensorSchemas {
        let hidden_width = hidden.columns();
        let Qwen3_5CheckpointWeightDtypes {
            embedding,
            projections,
            norms,
            ..
        } = self.checkpoint_weight_dtypes;
        let embedding_and_lm_head_shape = vec![
            u64::from(embedding_row_count.get()),
            u64::from(hidden_width.get()),
        ];
        let embedding_tensor_name =
            Qwen3_5TensorName::EmbedTokens.checkpoint_name(&self.checkpoint_layout);
        let final_norm_tensor_name =
            Qwen3_5TensorName::Norm.checkpoint_name(&self.checkpoint_layout);
        let mut consumed_entries = vec![TensorSchemaEntry::new(
            embedding_tensor_name.clone(),
            embedding_and_lm_head_shape.clone(),
            embedding.dtype(),
        )];
        let layers = layers
            .into_iter()
            .map(
                |LayoutWithSchemaEntries {
                     layout,
                     schema_entries,
                 }| {
                    consumed_entries.extend(schema_entries);

                    layout
                },
            )
            .collect();

        consumed_entries.push(TensorSchemaEntry::new(
            final_norm_tensor_name.clone(),
            vec![u64::from(hidden_width.get())],
            norms,
        ));

        let lm_head = match self.lm_head {
            Qwen3_5LmHead::NotInModel => LmHeadLayout::NotInModel,
            Qwen3_5LmHead::TiedToEmbedding => LmHeadLayout::TiedToEmbedding,
            Qwen3_5LmHead::Untied => {
                let tensor_name =
                    Qwen3_5TensorName::LmHead.checkpoint_name(&self.checkpoint_layout);

                consumed_entries.push(TensorSchemaEntry::new(
                    tensor_name.clone(),
                    embedding_and_lm_head_shape,
                    projections,
                ));

                LmHeadLayout::Untied { tensor_name }
            }
        };

        DecoderLayoutAndTensorSchemas {
            decoder_layout: DecoderLayout {
                embedding: EmbeddingLayout {
                    tensor_name: embedding_tensor_name,
                    row_count: embedding_row_count,
                    width: hidden_width,
                    dtype: embedding,
                },
                attention: AttentionLayout {
                    heads: attention.heads,
                    rotary_position_embedding: attention.rotary_position_embedding,
                    kv_cache_dtype: self
                        .runtime_cache_dtypes
                        .kv_cache
                        .cache_dtype()
                        .safetensors_dtype(),
                },
                layers: DecoderStackLayout::Hybrid(HybridStackLayout {
                    delta_net: SharedDeltaNetLayout {
                        heads: delta_net.heads,
                        convolution_kernel_size: delta_net.convolution_kernel_size,
                        l2_norm_epsilon: Qwen3_5LinearAttention::l2_norm_epsilon(),
                        convolution_state_dtype: self
                            .runtime_cache_dtypes
                            .convolution_state
                            .safetensors_dtype(),
                        delta_rule_state_dtype: self
                            .runtime_cache_dtypes
                            .delta_rule_state
                            .safetensors_dtype(),
                    },
                    layers,
                }),
                final_norm: self
                    .rms_norm_layout(final_norm_tensor_name, RmsNormWeightForm::ZeroCentered),
                lm_head,
            },
            tensor_schemas: ConsumedAndIgnoredTensorSchemas {
                consumed: TensorSchema {
                    entries: consumed_entries,
                },
                ignored,
            },
        }
    }

    fn decoder_layer(
        &self,
        Qwen3_5DecoderShapes {
            hidden,
            attention,
            delta_net,
            ..
        }: &Qwen3_5DecoderShapes,
        modules: &Qwen3_5LayerModules<'_>,
        layer_kind: Qwen3_5LayerKind,
        LayoutWithSchemaEntries {
            layout: mlp,
            schema_entries: mlp_schema_entries,
        }: LayoutWithSchemaEntries<MlpLayout>,
        adaptation_of_projection: &dyn Fn(usize, Qwen3_5LayerTensor) -> ProjectionAdaptation,
    ) -> Result<
        LayoutWithSchemaEntries<DecoderLayerLayout<HybridTokenMixerLayout>>,
        Qwen3_5ArchitectureError,
    > {
        let projection_layout = |format, tensor: Qwen3_5LayerTensor, shape| ProjectionLayout {
            weights: modules.projection_weights(tensor.module_path_in_layer(), format, || {
                adaptation_of_projection(modules.layer_index, tensor)
            }),
            shape,
        };
        let LayoutWithSchemaEntries {
            layout: input_norm,
            schema_entries: input_norm_schema_entries,
        } = self.layer_norm(
            modules,
            Qwen3_5LayerParameter::InputLayernorm,
            RmsNormWeightForm::ZeroCentered,
            hidden.columns(),
        );
        let LayoutWithSchemaEntries {
            layout: post_attention_norm,
            schema_entries: post_attention_norm_schema_entries,
        } = self.layer_norm(
            modules,
            Qwen3_5LayerParameter::PostAttentionLayernorm,
            RmsNormWeightForm::ZeroCentered,
            hidden.columns(),
        );
        let token_mixer = match layer_kind {
            Qwen3_5LayerKind::FullAttention => self
                .gated_full_attention(attention, modules, &projection_layout)
                .map(|full_attention| {
                    full_attention.map_layout(HybridTokenMixerLayout::GatedFullAttention)
                }),
            Qwen3_5LayerKind::LinearAttention => self
                .gated_delta_net(delta_net, modules, &projection_layout)
                .map(|delta_net| delta_net.map_layout(HybridTokenMixerLayout::GatedDeltaNet)),
        };

        token_mixer.map(
            |LayoutWithSchemaEntries {
                 layout: token_mixer,
                 schema_entries: token_mixer_schema_entries,
             }| LayoutWithSchemaEntries {
                layout: DecoderLayerLayout {
                    input_norm,
                    token_mixer,
                    post_attention_norm,
                    mlp,
                },
                schema_entries: input_norm_schema_entries
                    .into_iter()
                    .chain(post_attention_norm_schema_entries)
                    .chain(mlp_schema_entries)
                    .chain(token_mixer_schema_entries)
                    .collect(),
            },
        )
    }

    fn decoder_shapes(&self) -> Result<Qwen3_5DecoderShapes, Qwen3_5ArchitectureError> {
        DecoderLayoutDimensionValue::non_zero_u32s([
            DecoderLayoutDimensionValue {
                dimension: DecoderLayoutDimension::EmbeddingRows,
                value: self.embedding_rows,
            },
            DecoderLayoutDimensionValue {
                dimension: DecoderLayoutDimension::HiddenWidth,
                value: self.hidden_size,
            },
        ])
        .map_err(Qwen3_5ArchitectureError::DecoderLayoutInvalid)
        .and_then(|[embedding_row_count, hidden_width]| {
            let hidden = ProjectionInputWidth::of_columns(hidden_width);

            self.full_attention
                .decoder_shapes(hidden)
                .and_then(|attention| {
                    self.linear_attention
                        .decoder_shapes(hidden)
                        .map(|delta_net| Qwen3_5DecoderShapes {
                            embedding_row_count,
                            hidden,
                            attention,
                            delta_net,
                        })
                })
        })
    }

    fn gated_delta_net(
        &self,
        &Qwen3_5DeltaNetShapes {
            query_key_value,
            output_gate,
            per_value_head,
            output,
            heads,
            convolution_kernel_size,
        }: &Qwen3_5DeltaNetShapes,
        modules: &Qwen3_5LayerModules<'_>,
        projection_layout: &ProjectionLayoutOf<'_>,
    ) -> Result<LayoutWithSchemaEntries<GatedDeltaNetLayout>, Qwen3_5ArchitectureError> {
        let Qwen3_5ProjectionFormats {
            linear_attention: format,
            linear_attention_decay_and_beta: decay_and_beta_format,
            ..
        } = self.checkpoint_weight_dtypes.projection_formats;
        let value_head_count = vec![u64::from(heads.value_head_count.get())];
        let query_key_value_projection = projection_layout(
            format,
            Qwen3_5LayerTensor::LinearAttnInProjQkv,
            query_key_value,
        );
        let output_gate_projection =
            projection_layout(format, Qwen3_5LayerTensor::LinearAttnInProjZ, output_gate);
        let beta_projection = projection_layout(
            decay_and_beta_format,
            Qwen3_5LayerTensor::LinearAttnInProjB,
            per_value_head,
        );
        let decay_projection = projection_layout(
            decay_and_beta_format,
            Qwen3_5LayerTensor::LinearAttnInProjA,
            per_value_head,
        );
        let output_projection =
            projection_layout(format, Qwen3_5LayerTensor::LinearAttnOutProj, output);
        let LayoutWithSchemaEntries {
            layout: convolution_kernel_tensor_name,
            schema_entries: convolution_kernel_schema_entries,
        } = self.layer_parameter(
            modules,
            Qwen3_5LayerParameter::LinearAttnConv1d,
            vec![
                u64::from(query_key_value.output_width.get()),
                1,
                u64::from(convolution_kernel_size.get()),
            ],
        );
        let LayoutWithSchemaEntries {
            layout: dt_bias_tensor_name,
            schema_entries: dt_bias_schema_entries,
        } = self.layer_parameter(
            modules,
            Qwen3_5LayerParameter::LinearAttnDtBias,
            value_head_count.clone(),
        );
        let LayoutWithSchemaEntries {
            layout: a_log_tensor_name,
            schema_entries: a_log_schema_entries,
        } = self.layer_parameter(
            modules,
            Qwen3_5LayerParameter::LinearAttnALog,
            value_head_count,
        );
        let LayoutWithSchemaEntries {
            layout: output_norm,
            schema_entries: output_norm_schema_entries,
        } = self.layer_norm(
            modules,
            Qwen3_5LayerParameter::LinearAttnNorm,
            RmsNormWeightForm::Scale,
            heads.value_head_dimension,
        );
        modules
            .consumed_schema_entries_of_projections(&[
                &query_key_value_projection,
                &output_gate_projection,
                &beta_projection,
                &decay_projection,
            ])
            .and_then(|input_projection_schema_entries| {
                modules
                    .consumed_schema_entries_of_projections(&[&output_projection])
                    .map(|output_projection_schema_entries| LayoutWithSchemaEntries {
                        layout: GatedDeltaNetLayout {
                            query_key_value_projection,
                            output_gate_projection,
                            beta_projection,
                            decay_projection,
                            convolution_kernel_tensor_name,
                            a_log_tensor_name,
                            dt_bias_tensor_name,
                            output_norm,
                            output_projection,
                        },
                        schema_entries: input_projection_schema_entries
                            .into_iter()
                            .chain(convolution_kernel_schema_entries)
                            .chain(dt_bias_schema_entries)
                            .chain(a_log_schema_entries)
                            .chain(output_norm_schema_entries)
                            .chain(output_projection_schema_entries)
                            .collect(),
                    })
            })
    }

    fn gated_full_attention(
        &self,
        &Qwen3_5AttentionShapes {
            query_and_gate,
            key_or_value,
            output,
            heads,
            ..
        }: &Qwen3_5AttentionShapes,
        modules: &Qwen3_5LayerModules<'_>,
        projection_layout: &ProjectionLayoutOf<'_>,
    ) -> Result<LayoutWithSchemaEntries<FullAttentionLayout>, Qwen3_5ArchitectureError> {
        let format = self
            .checkpoint_weight_dtypes
            .projection_formats
            .full_attention;
        let query_projection =
            projection_layout(format, Qwen3_5LayerTensor::SelfAttnQProj, query_and_gate);
        let key_projection =
            projection_layout(format, Qwen3_5LayerTensor::SelfAttnKProj, key_or_value);
        let value_projection =
            projection_layout(format, Qwen3_5LayerTensor::SelfAttnVProj, key_or_value);
        let output_projection =
            projection_layout(format, Qwen3_5LayerTensor::SelfAttnOProj, output);
        let LayoutWithSchemaEntries {
            layout: query_norm,
            schema_entries: query_norm_schema_entries,
        } = self.layer_norm(
            modules,
            Qwen3_5LayerParameter::SelfAttnQNorm,
            RmsNormWeightForm::ZeroCentered,
            heads.head_dimension,
        );
        let LayoutWithSchemaEntries {
            layout: key_norm,
            schema_entries: key_norm_schema_entries,
        } = self.layer_norm(
            modules,
            Qwen3_5LayerParameter::SelfAttnKNorm,
            RmsNormWeightForm::ZeroCentered,
            heads.head_dimension,
        );
        let LayoutWithSchemaEntries {
            layout: kv_cache_scale_tensors,
            schema_entries: kv_cache_scale_schema_entries,
        } = self.kv_cache_scales(modules);
        modules
            .consumed_schema_entries_of_projections(&[
                &query_projection,
                &key_projection,
                &value_projection,
                &output_projection,
            ])
            .map(|projection_schema_entries| LayoutWithSchemaEntries {
                layout: FullAttentionLayout {
                    query_projection,
                    key_projection,
                    value_projection,
                    output_projection,
                    query_norm,
                    key_norm,
                    kv_cache_scale_tensors,
                },
                schema_entries: projection_schema_entries
                    .into_iter()
                    .chain(query_norm_schema_entries)
                    .chain(key_norm_schema_entries)
                    .chain(kv_cache_scale_schema_entries)
                    .collect(),
            })
    }

    fn ignored_tensor_schema(
        &self,
        shapes: &Qwen3_5DecoderShapes,
    ) -> Result<TensorSchema, Qwen3_5ArchitectureError> {
        match self.checkpoint_layout {
            Qwen3_5CheckpointLayout::ConditionalGeneration {
                vision_encoder,
                multi_token_prediction,
                ignored_tensor_dtype,
            } => self.vision_and_multi_token_prediction_schema(
                shapes,
                &vision_encoder,
                multi_token_prediction,
                ignored_tensor_dtype,
            ),
            Qwen3_5CheckpointLayout::ConditionalGenerationWithoutMultiTokenPrediction {
                vision_encoder,
                ignored_tensor_dtype,
            } => self
                .vision_encoder_schema_entries(&vision_encoder, ignored_tensor_dtype)
                .map(|entries| TensorSchema { entries }),
            Qwen3_5CheckpointLayout::LanguageModelOfConditionalGeneration
            | Qwen3_5CheckpointLayout::TextModel => Ok(TensorSchema {
                entries: Vec::new(),
            }),
        }
    }

    fn kv_cache_scales(
        &self,
        modules: &Qwen3_5LayerModules<'_>,
    ) -> LayoutWithSchemaEntries<KvCacheScaleTensors> {
        match self.runtime_cache_dtypes.kv_cache {
            Qwen3_5KvCacheFormat::Bf16 => LayoutWithSchemaEntries {
                layout: KvCacheScaleTensors::Absent,
                schema_entries: Vec::new(),
            },
            Qwen3_5KvCacheFormat::Fp8E4m3WithStaticScales { scale_dtype } => {
                let key_scale_tensor_name =
                    self.layer_tensor_name(modules, Qwen3_5LayerTensor::SelfAttnKScale);
                let value_scale_tensor_name =
                    self.layer_tensor_name(modules, Qwen3_5LayerTensor::SelfAttnVScale);

                LayoutWithSchemaEntries {
                    schema_entries: vec![
                        TensorSchemaEntry::new(key_scale_tensor_name.clone(), vec![1], scale_dtype),
                        TensorSchemaEntry::new(
                            value_scale_tensor_name.clone(),
                            vec![1],
                            scale_dtype,
                        ),
                    ],
                    layout: KvCacheScaleTensors::Static {
                        key_scale_tensor_name,
                        value_scale_tensor_name,
                    },
                }
            }
        }
    }

    fn layer_count_of_kind(
        &self,
        layer_kind: Qwen3_5LayerKind,
    ) -> Result<u64, Qwen3_5ArchitectureError> {
        let quantity = match layer_kind {
            Qwen3_5LayerKind::FullAttention => Qwen3_5Quantity::FullAttentionLayerCount,
            Qwen3_5LayerKind::LinearAttention => Qwen3_5Quantity::LinearAttentionLayerCount,
        };

        u64::try_from(self.layer_layout.layer_count_of_kind(layer_kind))
            .ok()
            .ok_or(Qwen3_5ArchitectureError::QuantityPastU64 { quantity })
    }

    const fn layer_modules(
        &self,
        stack: Qwen3_5LayerStack,
        layer_index: usize,
    ) -> Qwen3_5LayerModules<'_> {
        Qwen3_5LayerModules {
            checkpoint_layout: &self.checkpoint_layout,
            stack,
            layer_index,
            unquantized_projection_dtype: self.checkpoint_weight_dtypes.projections,
        }
    }

    fn layer_norm(
        &self,
        modules: &Qwen3_5LayerModules<'_>,
        parameter: Qwen3_5LayerParameter,
        weight_form: RmsNormWeightForm,
        width: NonZeroU32,
    ) -> LayoutWithSchemaEntries<RmsNormLayout> {
        self.layer_parameter(modules, parameter, vec![u64::from(width.get())])
            .map_layout(|weight_tensor_name| self.rms_norm_layout(weight_tensor_name, weight_form))
    }

    fn layer_parameter(
        &self,
        modules: &Qwen3_5LayerModules<'_>,
        parameter: Qwen3_5LayerParameter,
        shape: Vec<u64>,
    ) -> LayoutWithSchemaEntries<String> {
        let tensor_name = self.layer_tensor_name(modules, parameter.tensor());

        LayoutWithSchemaEntries {
            schema_entries: vec![TensorSchemaEntry::new(
                tensor_name.clone(),
                shape,
                self.checkpoint_weight_dtypes
                    .layer_parameter_dtype(parameter),
            )],
            layout: tensor_name,
        }
    }

    fn layer_tensor_name(
        &self,
        &Qwen3_5LayerModules {
            stack, layer_index, ..
        }: &Qwen3_5LayerModules<'_>,
        tensor: Qwen3_5LayerTensor,
    ) -> String {
        Qwen3_5TensorName::Layer {
            stack,
            layer_index,
            tensor,
        }
        .checkpoint_name(&self.checkpoint_layout)
    }

    fn layers_of_stack(
        &self,
        shapes: &Qwen3_5DecoderShapes,
        stack: Qwen3_5LayerStack,
        layer_kinds: &[Qwen3_5LayerKind],
        adaptation_of_projection: &dyn Fn(usize, Qwen3_5LayerTensor) -> ProjectionAdaptation,
    ) -> Result<
        Vec<LayoutWithSchemaEntries<DecoderLayerLayout<HybridTokenMixerLayout>>>,
        Qwen3_5ArchitectureError,
    > {
        let modules_of_each_layer: Vec<Qwen3_5LayerModules<'_>> = (0..layer_kinds.len())
            .map(|layer_index| self.layer_modules(stack, layer_index))
            .collect();

        self.mlp
            .mlp_of_each_layer(
                &modules_of_each_layer,
                shapes.hidden,
                adaptation_of_projection,
            )
            .and_then(|mlp_of_each_layer| {
                mlp_of_each_layer
                    .into_iter()
                    .zip(&modules_of_each_layer)
                    .zip(layer_kinds)
                    .map(|((mlp, modules), &layer_kind)| {
                        self.decoder_layer(
                            shapes,
                            modules,
                            layer_kind,
                            mlp,
                            adaptation_of_projection,
                        )
                    })
                    .collect()
            })
    }

    const fn rms_norm_layout(
        &self,
        weight_tensor_name: String,
        weight_form: RmsNormWeightForm,
    ) -> RmsNormLayout {
        RmsNormLayout {
            weight_tensor_name,
            weight_form,
            epsilon: self.rms_norm_epsilon,
        }
    }

    /// The multi-token-prediction `fc` projects the embedding and the hidden state concatenated, twice the hidden size wide, as `mtp.fc.weight` of the published Qwen3.5 checkpoints is shaped.
    fn vision_and_multi_token_prediction_schema(
        &self,
        shapes: &Qwen3_5DecoderShapes,
        vision_encoder: &Qwen3_5VisionEncoder,
        Qwen3_5MultiTokenPrediction { layer_count }: Qwen3_5MultiTokenPrediction,
        dtype: &'static dyn Dtype,
    ) -> Result<TensorSchema, Qwen3_5ArchitectureError> {
        let hidden = u64::from(shapes.hidden.columns().get());
        let concatenated_width = hidden.saturating_mul(2);
        let multi_token_prediction_entry = |tensor, shape| {
            TensorSchemaEntry::new(
                Qwen3_5TensorName::MultiTokenPrediction(tensor)
                    .checkpoint_name(&self.checkpoint_layout),
                shape,
                dtype,
            )
        };

        self.layers_of_stack(
            shapes,
            Qwen3_5LayerStack::MultiTokenPrediction,
            &vec![Qwen3_5LayerKind::FullAttention; layer_count],
            &|_layer_index, _tensor| ProjectionAdaptation::Unadapted,
        )
        .and_then(|layers| {
            self.vision_encoder_schema_entries(vision_encoder, dtype)
                .map(|vision| TensorSchema {
                    entries: vision
                        .into_iter()
                        .chain([
                            multi_token_prediction_entry(
                                Qwen3_5MultiTokenPredictionTensor::Fc,
                                vec![hidden, concatenated_width],
                            ),
                            multi_token_prediction_entry(
                                Qwen3_5MultiTokenPredictionTensor::Norm,
                                vec![hidden],
                            ),
                            multi_token_prediction_entry(
                                Qwen3_5MultiTokenPredictionTensor::PreFcNormEmbedding,
                                vec![hidden],
                            ),
                            multi_token_prediction_entry(
                                Qwen3_5MultiTokenPredictionTensor::PreFcNormHidden,
                                vec![hidden],
                            ),
                        ])
                        .chain(layers.into_iter().flat_map(
                            |LayoutWithSchemaEntries { schema_entries, .. }| schema_entries,
                        ))
                        .collect(),
                })
        })
    }

    fn vision_encoder_block_schema_entries(
        &self,
        Qwen3_5VisionEncoder {
            hidden_size: hidden,
            intermediate_size: intermediate,
            ..
        }: &Qwen3_5VisionEncoder,
        dtype: &'static dyn Dtype,
        block_index: usize,
        query_key_value_projection_width: u64,
    ) -> [TensorSchemaEntry; 12] {
        let hidden = *hidden;
        let intermediate = *intermediate;
        let block_entry = |tensor, shape| {
            TensorSchemaEntry::new(
                Qwen3_5TensorName::VisionEncoderBlock {
                    block_index,
                    tensor,
                }
                .checkpoint_name(&self.checkpoint_layout),
                shape,
                dtype,
            )
        };

        [
            block_entry(Qwen3_5VisionEncoderBlockTensor::AttnProjBias, vec![hidden]),
            block_entry(
                Qwen3_5VisionEncoderBlockTensor::AttnProjWeight,
                vec![hidden, hidden],
            ),
            block_entry(
                Qwen3_5VisionEncoderBlockTensor::AttnQkvBias,
                vec![query_key_value_projection_width],
            ),
            block_entry(
                Qwen3_5VisionEncoderBlockTensor::AttnQkvWeight,
                vec![query_key_value_projection_width, hidden],
            ),
            block_entry(
                Qwen3_5VisionEncoderBlockTensor::MlpLinearFc1Bias,
                vec![intermediate],
            ),
            block_entry(
                Qwen3_5VisionEncoderBlockTensor::MlpLinearFc1Weight,
                vec![intermediate, hidden],
            ),
            block_entry(
                Qwen3_5VisionEncoderBlockTensor::MlpLinearFc2Bias,
                vec![hidden],
            ),
            block_entry(
                Qwen3_5VisionEncoderBlockTensor::MlpLinearFc2Weight,
                vec![hidden, intermediate],
            ),
            block_entry(Qwen3_5VisionEncoderBlockTensor::Norm1Bias, vec![hidden]),
            block_entry(Qwen3_5VisionEncoderBlockTensor::Norm1Weight, vec![hidden]),
            block_entry(Qwen3_5VisionEncoderBlockTensor::Norm2Bias, vec![hidden]),
            block_entry(Qwen3_5VisionEncoderBlockTensor::Norm2Weight, vec![hidden]),
        ]
    }

    fn vision_encoder_schema_entries(
        &self,
        vision: &Qwen3_5VisionEncoder,
        dtype: &'static dyn Dtype,
    ) -> Result<Vec<TensorSchemaEntry>, Qwen3_5ArchitectureError> {
        let hidden = vision.hidden_size;
        let vision_entry = |tensor, shape| {
            TensorSchemaEntry::new(
                Qwen3_5TensorName::VisionEncoder(tensor).checkpoint_name(&self.checkpoint_layout),
                shape,
                dtype,
            )
        };

        vision
            .query_key_value_projection_width()
            .and_then(|query_key_value_projection_width| {
                vision.merger_hidden_width().map(|merger_hidden_width| {
                    (0..vision.block_count)
                        .flat_map(|block_index| {
                            self.vision_encoder_block_schema_entries(
                                vision,
                                dtype,
                                block_index,
                                query_key_value_projection_width,
                            )
                        })
                        .chain([
                            vision_entry(
                                Qwen3_5VisionEncoderTensor::MergerLinearFc1Bias,
                                vec![merger_hidden_width],
                            ),
                            vision_entry(
                                Qwen3_5VisionEncoderTensor::MergerLinearFc1Weight,
                                vec![merger_hidden_width, merger_hidden_width],
                            ),
                            vision_entry(
                                Qwen3_5VisionEncoderTensor::MergerLinearFc2Bias,
                                vec![self.hidden_size],
                            ),
                            vision_entry(
                                Qwen3_5VisionEncoderTensor::MergerLinearFc2Weight,
                                vec![self.hidden_size, merger_hidden_width],
                            ),
                            vision_entry(Qwen3_5VisionEncoderTensor::MergerNormBias, vec![hidden]),
                            vision_entry(
                                Qwen3_5VisionEncoderTensor::MergerNormWeight,
                                vec![hidden],
                            ),
                            vision_entry(
                                Qwen3_5VisionEncoderTensor::PatchEmbedProjBias,
                                vec![hidden],
                            ),
                            vision_entry(
                                Qwen3_5VisionEncoderTensor::PatchEmbedProjWeight,
                                vec![
                                    hidden,
                                    vision.input_channels,
                                    vision.temporal_patch_size,
                                    vision.patch_size,
                                    vision.patch_size,
                                ],
                            ),
                            vision_entry(
                                Qwen3_5VisionEncoderTensor::PosEmbedWeight,
                                vec![vision.position_embedding_count, hidden],
                            ),
                        ])
                        .collect()
                })
            })
    }
}
