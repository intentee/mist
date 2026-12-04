use std::iter;

use mist_decoder_layout::attention_layout::AttentionLayout;
use mist_decoder_layout::checked_layout_dimensions::checked_layout_dimensions;
use mist_decoder_layout::decoder_layer_layout::DecoderLayerLayout;
use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_decoder_layout::decoder_stack_layout::DecoderStackLayout;
use mist_decoder_layout::embedding_layout::EmbeddingLayout;
use mist_decoder_layout::full_attention_layout::FullAttentionLayout;
use mist_decoder_layout::gated_delta_net_layout::GatedDeltaNetLayout;
use mist_decoder_layout::hybrid_stack_layout::HybridStackLayout;
use mist_decoder_layout::hybrid_token_mixer_layout::HybridTokenMixerLayout;
use mist_decoder_layout::kv_cache_scale_tensors::KvCacheScaleTensors;
use mist_decoder_layout::lm_head_layout::LmHeadLayout;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_decoder_layout::projection_format::ProjectionFormat;
use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_decoder_layout::projection_shape::ProjectionShape;
use mist_decoder_layout::rms_norm_layout::RmsNormLayout;
use mist_decoder_layout::rms_norm_weight_form::RmsNormWeightForm;
use mist_decoder_layout::shared_delta_net_layout::SharedDeltaNetLayout;

use mist_dtype::dtype::Dtype;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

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
use crate::qwen3_5_runtime_cache_dtypes::Qwen3_5RuntimeCacheDtypes;
use crate::qwen3_5_schema_entries::Qwen3_5SchemaEntries;
use crate::qwen3_5_tensor_name::Qwen3_5TensorName;
use crate::qwen3_5_vision_encoder::Qwen3_5VisionEncoder;
use crate::qwen3_5_vision_encoder_block_tensor::Qwen3_5VisionEncoderBlockTensor;
use crate::qwen3_5_vision_encoder_tensor::Qwen3_5VisionEncoderTensor;

#[derive(Clone, Copy, Debug)]
pub struct Qwen3_5Architecture {
    pub hidden_size: u64,
    pub mlp: &'static dyn Qwen3_5Mlp,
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
    #[must_use]
    pub fn checked_adapted_decoder_layout(
        &self,
        adaptation_of_projection: &dyn Fn(usize, Qwen3_5LayerTensor) -> ProjectionAdaptation,
    ) -> Option<DecoderLayout> {
        self.checked_decoder_shapes().and_then(|shapes| {
            self.layer_layout
                .layer_kinds()
                .enumerate()
                .map(|(layer_index, layer_kind)| {
                    self.decoder_layer_layout(
                        &shapes,
                        layer_index,
                        layer_kind,
                        adaptation_of_projection,
                    )
                })
                .collect::<Option<Vec<DecoderLayerLayout<HybridTokenMixerLayout>>>>()
                .map(|layers| DecoderLayout {
                    embedding: EmbeddingLayout {
                        tensor_name: Qwen3_5TensorName::EmbedTokens
                            .checkpoint_name(&self.checkpoint_layout),
                        row_count: shapes.embedding_row_count,
                        width: shapes.hidden_width,
                        dtype: self.checkpoint_weight_dtypes.embedding,
                    },
                    attention: AttentionLayout {
                        heads: shapes.attention.heads,
                        rotary_position_embedding: shapes.attention.rotary_position_embedding,
                        kv_cache_dtype: self
                            .runtime_cache_dtypes
                            .kv_cache
                            .cache_dtype()
                            .safetensors_dtype(),
                    },
                    layers: DecoderStackLayout::Hybrid(HybridStackLayout {
                        delta_net: SharedDeltaNetLayout {
                            heads: shapes.delta_net.heads,
                            convolution_kernel_size: shapes.delta_net.convolution_kernel_size,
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
                    final_norm: self.rms_norm_layout(
                        Qwen3_5TensorName::Norm.checkpoint_name(&self.checkpoint_layout),
                        RmsNormWeightForm::ZeroCentered,
                    ),
                    lm_head: match self.lm_head {
                        Qwen3_5LmHead::NotInModel => LmHeadLayout::NotInModel,
                        Qwen3_5LmHead::TiedToEmbedding => LmHeadLayout::TiedToEmbedding,
                        Qwen3_5LmHead::Untied => LmHeadLayout::Untied {
                            tensor_name: Qwen3_5TensorName::LmHead
                                .checkpoint_name(&self.checkpoint_layout),
                        },
                    },
                })
        })
    }

    fn checked_decoder_shapes(&self) -> Option<Qwen3_5DecoderShapes> {
        checked_layout_dimensions([Some(self.embedding_rows), Some(self.hidden_size)]).and_then(
            |[embedding_row_count, hidden_width]| {
                self.full_attention
                    .checked_decoder_shapes(hidden_width)
                    .zip(self.linear_attention.checked_decoder_shapes(hidden_width))
                    .map(|(attention, delta_net)| Qwen3_5DecoderShapes {
                        embedding_row_count,
                        hidden_width,
                        attention,
                        delta_net,
                    })
            },
        )
    }

    fn checked_layer_count(&self, layer_kind: Qwen3_5LayerKind) -> Option<u64> {
        u64::try_from(self.layer_layout.layer_count_of_kind(layer_kind)).ok()
    }

    fn decoder_layer_layout(
        &self,
        Qwen3_5DecoderShapes {
            attention,
            delta_net,
            ..
        }: &Qwen3_5DecoderShapes,
        layer_index: usize,
        layer_kind: Qwen3_5LayerKind,
        adaptation_of_projection: &dyn Fn(usize, Qwen3_5LayerTensor) -> ProjectionAdaptation,
    ) -> Option<DecoderLayerLayout<HybridTokenMixerLayout>> {
        let modules = self.layer_modules(Qwen3_5LayerStack::LanguageModel, layer_index);
        let projection_layout = |format, tensor: Qwen3_5LayerTensor, shape| ProjectionLayout {
            weights: modules.projection_weights(tensor.module_path_in_layer(), format, || {
                adaptation_of_projection(layer_index, tensor)
            }),
            shape,
        };

        self.mlp
            .checked_layout(&modules, self.hidden_size, &|tensor| {
                adaptation_of_projection(layer_index, tensor)
            })
            .map(|mlp| DecoderLayerLayout {
                input_norm: self.layer_rms_norm_layout(
                    layer_index,
                    Qwen3_5LayerTensor::InputLayernorm,
                    RmsNormWeightForm::ZeroCentered,
                ),
                token_mixer: match layer_kind {
                    Qwen3_5LayerKind::FullAttention => HybridTokenMixerLayout::GatedFullAttention(
                        self.gated_full_attention_layout(
                            attention,
                            layer_index,
                            &projection_layout,
                        ),
                    ),
                    Qwen3_5LayerKind::LinearAttention => HybridTokenMixerLayout::GatedDeltaNet(
                        self.gated_delta_net_layout(delta_net, layer_index, &projection_layout),
                    ),
                },
                post_attention_norm: self.layer_rms_norm_layout(
                    layer_index,
                    Qwen3_5LayerTensor::PostAttentionLayernorm,
                    RmsNormWeightForm::ZeroCentered,
                ),
                mlp,
            })
    }

    fn full_attention_schema_entries(
        &self,
        stack: Qwen3_5LayerStack,
        layer_index: usize,
    ) -> Option<Qwen3_5SchemaEntries> {
        let hidden = self.hidden_size;
        let attention = self.full_attention;
        let format = self
            .checkpoint_weight_dtypes
            .projection_formats
            .full_attention;
        let projection_entries = |tensor, output_width, input_width| {
            self.layer_projection_entries(
                stack,
                layer_index,
                tensor,
                format,
                output_width,
                input_width,
            )
        };

        attention
            .checked_query_and_gate_projection_width()
            .zip(attention.checked_key_or_value_width())
            .zip(attention.checked_query_width())
            .and_then(
                |((query_and_gate_width, key_or_value_width), query_width)| {
                    [
                        projection_entries(
                            Qwen3_5LayerTensor::SelfAttnQProj,
                            query_and_gate_width,
                            hidden,
                        ),
                        projection_entries(
                            Qwen3_5LayerTensor::SelfAttnKProj,
                            key_or_value_width,
                            hidden,
                        ),
                        projection_entries(
                            Qwen3_5LayerTensor::SelfAttnVProj,
                            key_or_value_width,
                            hidden,
                        ),
                        projection_entries(Qwen3_5LayerTensor::SelfAttnOProj, hidden, query_width),
                        Some(Qwen3_5SchemaEntries::consumed(vec![
                            self.layer_entry(
                                stack,
                                layer_index,
                                Qwen3_5LayerParameter::SelfAttnQNorm,
                                vec![attention.head_dimension],
                            ),
                            self.layer_entry(
                                stack,
                                layer_index,
                                Qwen3_5LayerParameter::SelfAttnKNorm,
                                vec![attention.head_dimension],
                            ),
                        ])),
                        Some(Qwen3_5SchemaEntries::consumed(
                            self.kv_cache_scale_schema_entries(stack, layer_index),
                        )),
                    ]
                    .into_iter()
                    .collect::<Option<Vec<Qwen3_5SchemaEntries>>>()
                    .map(Qwen3_5SchemaEntries::concatenated)
                },
            )
    }

    fn gated_delta_net_layout(
        &self,
        &Qwen3_5DeltaNetShapes {
            query_key_value,
            output_gate,
            per_value_head,
            output,
            ..
        }: &Qwen3_5DeltaNetShapes,
        layer_index: usize,
        projection_layout: &dyn Fn(
            ProjectionFormat,
            Qwen3_5LayerTensor,
            ProjectionShape,
        ) -> ProjectionLayout,
    ) -> GatedDeltaNetLayout {
        let tensor_name =
            |tensor| self.layer_tensor_name(Qwen3_5LayerStack::LanguageModel, layer_index, tensor);
        let decay_and_beta_format = self
            .checkpoint_weight_dtypes
            .projection_formats
            .linear_attention_decay_and_beta;
        let format = self
            .checkpoint_weight_dtypes
            .projection_formats
            .linear_attention;

        GatedDeltaNetLayout {
            query_key_value_projection: projection_layout(
                format,
                Qwen3_5LayerTensor::LinearAttnInProjQkv,
                query_key_value,
            ),
            output_gate_projection: projection_layout(
                format,
                Qwen3_5LayerTensor::LinearAttnInProjZ,
                output_gate,
            ),
            beta_projection: projection_layout(
                decay_and_beta_format,
                Qwen3_5LayerTensor::LinearAttnInProjB,
                per_value_head,
            ),
            decay_projection: projection_layout(
                decay_and_beta_format,
                Qwen3_5LayerTensor::LinearAttnInProjA,
                per_value_head,
            ),
            convolution_kernel_tensor_name: tensor_name(Qwen3_5LayerTensor::LinearAttnConv1d),
            a_log_tensor_name: tensor_name(Qwen3_5LayerTensor::LinearAttnALog),
            dt_bias_tensor_name: tensor_name(Qwen3_5LayerTensor::LinearAttnDtBias),
            output_norm: self.layer_rms_norm_layout(
                layer_index,
                Qwen3_5LayerTensor::LinearAttnNorm,
                RmsNormWeightForm::Scale,
            ),
            output_projection: projection_layout(
                format,
                Qwen3_5LayerTensor::LinearAttnOutProj,
                output,
            ),
        }
    }

    fn gated_full_attention_layout(
        &self,
        &Qwen3_5AttentionShapes {
            query_and_gate,
            key_or_value,
            output,
            ..
        }: &Qwen3_5AttentionShapes,
        layer_index: usize,
        projection_layout: &dyn Fn(
            ProjectionFormat,
            Qwen3_5LayerTensor,
            ProjectionShape,
        ) -> ProjectionLayout,
    ) -> FullAttentionLayout {
        let format = self
            .checkpoint_weight_dtypes
            .projection_formats
            .full_attention;

        FullAttentionLayout {
            query_projection: projection_layout(
                format,
                Qwen3_5LayerTensor::SelfAttnQProj,
                query_and_gate,
            ),
            key_projection: projection_layout(
                format,
                Qwen3_5LayerTensor::SelfAttnKProj,
                key_or_value,
            ),
            value_projection: projection_layout(
                format,
                Qwen3_5LayerTensor::SelfAttnVProj,
                key_or_value,
            ),
            output_projection: projection_layout(format, Qwen3_5LayerTensor::SelfAttnOProj, output),
            query_norm: self.layer_rms_norm_layout(
                layer_index,
                Qwen3_5LayerTensor::SelfAttnQNorm,
                RmsNormWeightForm::ZeroCentered,
            ),
            key_norm: self.layer_rms_norm_layout(
                layer_index,
                Qwen3_5LayerTensor::SelfAttnKNorm,
                RmsNormWeightForm::ZeroCentered,
            ),
            kv_cache_scale_tensors: self.kv_cache_scale_tensors(layer_index),
        }
    }

    fn kv_cache_scale_schema_entries(
        &self,
        stack: Qwen3_5LayerStack,
        layer_index: usize,
    ) -> Vec<TensorSchemaEntry> {
        match self.runtime_cache_dtypes.kv_cache {
            Qwen3_5KvCacheFormat::Bf16 => Vec::new(),
            Qwen3_5KvCacheFormat::Fp8E4m3WithStaticScales { scale_dtype } => [
                Qwen3_5LayerTensor::SelfAttnKScale,
                Qwen3_5LayerTensor::SelfAttnVScale,
            ]
            .map(|tensor| {
                TensorSchemaEntry::new(
                    self.layer_tensor_name(stack, layer_index, tensor),
                    vec![1],
                    scale_dtype,
                )
            })
            .into(),
        }
    }

    fn kv_cache_scale_tensors(&self, layer_index: usize) -> KvCacheScaleTensors {
        match self.runtime_cache_dtypes.kv_cache {
            Qwen3_5KvCacheFormat::Bf16 => KvCacheScaleTensors::Absent,
            Qwen3_5KvCacheFormat::Fp8E4m3WithStaticScales { .. } => KvCacheScaleTensors::Static {
                key_scale_tensor_name: self.layer_tensor_name(
                    Qwen3_5LayerStack::LanguageModel,
                    layer_index,
                    Qwen3_5LayerTensor::SelfAttnKScale,
                ),
                value_scale_tensor_name: self.layer_tensor_name(
                    Qwen3_5LayerStack::LanguageModel,
                    layer_index,
                    Qwen3_5LayerTensor::SelfAttnVScale,
                ),
            },
        }
    }

    fn language_model_layer_schema_entries(&self) -> Option<Vec<Qwen3_5SchemaEntries>> {
        self.layer_layout
            .layer_kinds()
            .enumerate()
            .map(|(index, layer_kind)| {
                self.layer_schema_entries(Qwen3_5LayerStack::LanguageModel, index, layer_kind)
            })
            .collect()
    }

    fn layer_entry(
        &self,
        stack: Qwen3_5LayerStack,
        layer_index: usize,
        parameter: Qwen3_5LayerParameter,
        shape: Vec<u64>,
    ) -> TensorSchemaEntry {
        TensorSchemaEntry::new(
            self.layer_tensor_name(stack, layer_index, parameter.tensor()),
            shape,
            self.checkpoint_weight_dtypes
                .layer_parameter_dtype(parameter),
        )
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

    fn layer_norms_and_mlp_schema_entries(
        &self,
        stack: Qwen3_5LayerStack,
        layer_index: usize,
    ) -> Option<Qwen3_5SchemaEntries> {
        let hidden = self.hidden_size;

        self.mlp
            .checked_schema_entries(&self.layer_modules(stack, layer_index), hidden)
            .map(|mlp| {
                Qwen3_5SchemaEntries::concatenated(vec![
                    Qwen3_5SchemaEntries::consumed(vec![
                        self.layer_entry(
                            stack,
                            layer_index,
                            Qwen3_5LayerParameter::InputLayernorm,
                            vec![hidden],
                        ),
                        self.layer_entry(
                            stack,
                            layer_index,
                            Qwen3_5LayerParameter::PostAttentionLayernorm,
                            vec![hidden],
                        ),
                    ]),
                    mlp,
                ])
            })
    }

    fn layer_projection_entries(
        &self,
        stack: Qwen3_5LayerStack,
        layer_index: usize,
        tensor: Qwen3_5LayerTensor,
        format: ProjectionFormat,
        output_width: u64,
        input_width: u64,
    ) -> Option<Qwen3_5SchemaEntries> {
        self.layer_modules(stack, layer_index)
            .checked_projection_schema_entries(
                tensor.module_path_in_layer(),
                format,
                output_width,
                input_width,
            )
    }

    fn layer_rms_norm_layout(
        &self,
        layer_index: usize,
        tensor: Qwen3_5LayerTensor,
        weight_form: RmsNormWeightForm,
    ) -> RmsNormLayout {
        self.rms_norm_layout(
            self.layer_tensor_name(Qwen3_5LayerStack::LanguageModel, layer_index, tensor),
            weight_form,
        )
    }

    fn layer_schema_entries(
        &self,
        stack: Qwen3_5LayerStack,
        index: usize,
        layer_kind: Qwen3_5LayerKind,
    ) -> Option<Qwen3_5SchemaEntries> {
        let mixer = match layer_kind {
            Qwen3_5LayerKind::FullAttention => self.full_attention_schema_entries(stack, index),
            Qwen3_5LayerKind::LinearAttention => self.linear_attention_schema_entries(stack, index),
        };

        mixer
            .zip(self.layer_norms_and_mlp_schema_entries(stack, index))
            .map(|(mixer, norms_and_mlp)| {
                Qwen3_5SchemaEntries::concatenated(vec![norms_and_mlp, mixer])
            })
    }

    fn layer_tensor_name(
        &self,
        stack: Qwen3_5LayerStack,
        layer_index: usize,
        tensor: Qwen3_5LayerTensor,
    ) -> String {
        Qwen3_5TensorName::Layer {
            stack,
            layer_index,
            tensor,
        }
        .checkpoint_name(&self.checkpoint_layout)
    }

    fn linear_attention_schema_entries(
        &self,
        stack: Qwen3_5LayerStack,
        layer_index: usize,
    ) -> Option<Qwen3_5SchemaEntries> {
        let hidden = self.hidden_size;
        let linear = self.linear_attention;
        let formats = self.checkpoint_weight_dtypes.projection_formats;
        let projection_entries = |tensor, format, output_width, input_width| {
            self.layer_projection_entries(
                stack,
                layer_index,
                tensor,
                format,
                output_width,
                input_width,
            )
        };
        let entry = |tensor, shape| {
            Some(Qwen3_5SchemaEntries::consumed(vec![self.layer_entry(
                stack,
                layer_index,
                tensor,
                shape,
            )]))
        };

        linear
            .checked_convolution_channels()
            .zip(linear.checked_value_width())
            .and_then(|(channels, value_width)| {
                [
                    projection_entries(
                        Qwen3_5LayerTensor::LinearAttnInProjQkv,
                        formats.linear_attention,
                        channels,
                        hidden,
                    ),
                    projection_entries(
                        Qwen3_5LayerTensor::LinearAttnInProjZ,
                        formats.linear_attention,
                        value_width,
                        hidden,
                    ),
                    projection_entries(
                        Qwen3_5LayerTensor::LinearAttnInProjB,
                        formats.linear_attention_decay_and_beta,
                        linear.value_heads,
                        hidden,
                    ),
                    projection_entries(
                        Qwen3_5LayerTensor::LinearAttnInProjA,
                        formats.linear_attention_decay_and_beta,
                        linear.value_heads,
                        hidden,
                    ),
                    entry(
                        Qwen3_5LayerParameter::LinearAttnConv1d,
                        vec![channels, 1, linear.convolution_kernel_size],
                    ),
                    entry(
                        Qwen3_5LayerParameter::LinearAttnDtBias,
                        vec![linear.value_heads],
                    ),
                    entry(
                        Qwen3_5LayerParameter::LinearAttnALog,
                        vec![linear.value_heads],
                    ),
                    entry(
                        Qwen3_5LayerParameter::LinearAttnNorm,
                        vec![linear.value_head_dimension],
                    ),
                    projection_entries(
                        Qwen3_5LayerTensor::LinearAttnOutProj,
                        formats.linear_attention,
                        hidden,
                        value_width,
                    ),
                ]
                .into_iter()
                .collect::<Option<Vec<Qwen3_5SchemaEntries>>>()
                .map(Qwen3_5SchemaEntries::concatenated)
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

    fn vision_and_multi_token_prediction_schema(
        &self,
        vision_encoder: &Qwen3_5VisionEncoder,
        Qwen3_5MultiTokenPrediction { layer_count }: Qwen3_5MultiTokenPrediction,
        dtype: &'static dyn Dtype,
    ) -> Option<TensorSchema> {
        let hidden = self.hidden_size;
        let multi_token_prediction_entry = |tensor, shape| {
            TensorSchemaEntry::new(
                Qwen3_5TensorName::MultiTokenPrediction(tensor)
                    .checkpoint_name(&self.checkpoint_layout),
                shape,
                dtype,
            )
        };

        (0..layer_count)
            .map(|layer_index| {
                self.layer_schema_entries(
                    Qwen3_5LayerStack::MultiTokenPrediction,
                    layer_index,
                    Qwen3_5LayerKind::FullAttention,
                )
            })
            .collect::<Option<Vec<Qwen3_5SchemaEntries>>>()
            .zip(hidden.checked_mul(2))
            .zip(self.vision_encoder_schema_entries(vision_encoder, dtype))
            .map(|((layers, concatenated_width), vision)| TensorSchema {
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
                        |Qwen3_5SchemaEntries { consumed, ignored }| {
                            consumed.into_iter().chain(ignored)
                        },
                    ))
                    .collect(),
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
    ) -> Option<Vec<TensorSchemaEntry>> {
        let hidden = vision.hidden_size;
        let vision_entry = |tensor, shape| {
            TensorSchemaEntry::new(
                Qwen3_5TensorName::VisionEncoder(tensor).checkpoint_name(&self.checkpoint_layout),
                shape,
                dtype,
            )
        };

        vision
            .checked_query_key_value_projection_width()
            .zip(vision.checked_merger_hidden_width())
            .map(|(query_key_value_projection_width, merger_hidden_width)| {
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
                        vision_entry(Qwen3_5VisionEncoderTensor::MergerNormWeight, vec![hidden]),
                        vision_entry(Qwen3_5VisionEncoderTensor::PatchEmbedProjBias, vec![hidden]),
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
    }
}

impl CheckpointTensorSchemas for Qwen3_5Architecture {
    fn checked_consumed_tensor_schema(&self) -> Option<TensorSchema> {
        let hidden = self.hidden_size;
        let Qwen3_5CheckpointWeightDtypes {
            embedding,
            projections,
            norms,
            ..
        } = self.checkpoint_weight_dtypes;
        let embedding = TensorSchemaEntry::new(
            Qwen3_5TensorName::EmbedTokens.checkpoint_name(&self.checkpoint_layout),
            vec![self.embedding_rows, hidden],
            embedding.dtype(),
        );
        let final_norm = TensorSchemaEntry::new(
            Qwen3_5TensorName::Norm.checkpoint_name(&self.checkpoint_layout),
            vec![hidden],
            norms,
        );
        let output_head = match self.lm_head {
            Qwen3_5LmHead::NotInModel | Qwen3_5LmHead::TiedToEmbedding => None,
            Qwen3_5LmHead::Untied => Some(TensorSchemaEntry::new(
                Qwen3_5TensorName::LmHead.checkpoint_name(&self.checkpoint_layout),
                vec![self.embedding_rows, hidden],
                projections,
            )),
        };

        self.language_model_layer_schema_entries()
            .map(|layers| TensorSchema {
                entries: iter::once(embedding)
                    .chain(
                        layers
                            .into_iter()
                            .flat_map(|Qwen3_5SchemaEntries { consumed, .. }| consumed),
                    )
                    .chain(iter::once(final_norm))
                    .chain(output_head)
                    .collect(),
            })
    }

    fn checked_ignored_tensor_schema(&self) -> Option<TensorSchema> {
        let checkpoint_layout_schema = match self.checkpoint_layout {
            Qwen3_5CheckpointLayout::ConditionalGeneration {
                vision_encoder,
                multi_token_prediction,
                ignored_tensor_dtype,
            } => self.vision_and_multi_token_prediction_schema(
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
            | Qwen3_5CheckpointLayout::TextModel => Some(TensorSchema {
                entries: Vec::new(),
            }),
        };

        checkpoint_layout_schema
            .zip(self.language_model_layer_schema_entries())
            .map(|(checkpoint_layout_schema, layers)| TensorSchema {
                entries: checkpoint_layout_schema
                    .entries
                    .into_iter()
                    .chain(
                        layers
                            .into_iter()
                            .flat_map(|Qwen3_5SchemaEntries { ignored, .. }| ignored),
                    )
                    .collect(),
            })
    }
}

impl ModelArchitecture for Qwen3_5Architecture {
    fn checked_decoder_layout(&self) -> Option<DecoderLayout> {
        self.checked_adapted_decoder_layout(&|_layer_index, _tensor| {
            ProjectionAdaptation::Unadapted
        })
    }

    fn checked_kv_cache_bytes_per_token(&self) -> Option<u64> {
        self.checked_layer_count(Qwen3_5LayerKind::FullAttention)
            .and_then(|layers| {
                self.full_attention
                    .checked_key_or_value_width()
                    .and_then(|width| layers.checked_mul(width))
            })
            .and_then(|elements| elements.checked_mul(2))
            .and_then(|elements| {
                self.runtime_cache_dtypes
                    .kv_cache
                    .cache_dtype()
                    .checked_storage_bytes(elements)
            })
    }

    fn checked_recurrent_state_bytes_per_sequence(&self) -> Option<u64> {
        let linear = self.linear_attention;
        let Qwen3_5RuntimeCacheDtypes {
            convolution_state,
            delta_rule_state,
            ..
        } = self.runtime_cache_dtypes;

        self.checked_layer_count(Qwen3_5LayerKind::LinearAttention)
            .and_then(|layers| {
                linear
                    .checked_convolution_state_elements_per_sequence_per_layer()
                    .and_then(|elements| convolution_state.checked_storage_bytes(elements))
                    .and_then(|convolution_bytes| {
                        linear
                            .checked_delta_rule_state_elements_per_sequence_per_layer()
                            .and_then(|elements| delta_rule_state.checked_storage_bytes(elements))
                            .and_then(|delta_rule_bytes| {
                                convolution_bytes.checked_add(delta_rule_bytes)
                            })
                    })
                    .and_then(|bytes_per_layer| layers.checked_mul(bytes_per_layer))
            })
    }
}
