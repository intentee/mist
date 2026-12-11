use std::num::NonZeroU32;

use mist_dtype::safetensors_dtype::SafetensorsDtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_transformer_decoder_tensor_inventory::attention_heads_layout::AttentionHeadsLayout;
use mist_transformer_decoder_tensor_inventory::attention_layout::AttentionLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layer_layout::DecoderLayerLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_transformer_decoder_tensor_inventory::decoder_layout_error::DecoderLayoutError;
use mist_transformer_decoder_tensor_inventory::decoder_stack_layout::DecoderStackLayout;
use mist_transformer_decoder_tensor_inventory::delta_rule_heads_layout::DeltaRuleHeadsLayout;
use mist_transformer_decoder_tensor_inventory::embedding_layout::EmbeddingLayout;
use mist_transformer_decoder_tensor_inventory::expert_projection_widths::ExpertProjectionWidths;
use mist_transformer_decoder_tensor_inventory::fp8_e4m3_projection_weights::Fp8E4m3ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::full_attention_layout::FullAttentionLayout;
use mist_transformer_decoder_tensor_inventory::gated_delta_net_layout::GatedDeltaNetLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_stack_layout::HybridStackLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_token_mixer_layout::HybridTokenMixerLayout;
use mist_transformer_decoder_tensor_inventory::kv_cache_scale_tensors::KvCacheScaleTensors;
use mist_transformer_decoder_tensor_inventory::lm_head_layout::LmHeadLayout;
use mist_transformer_decoder_tensor_inventory::mixture_of_experts_layout::MixtureOfExpertsLayout;
use mist_transformer_decoder_tensor_inventory::mlp_layout::MlpLayout;
use mist_transformer_decoder_tensor_inventory::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::nvfp4_swiglu_expert::Nvfp4SwigluExpert;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;
use mist_transformer_decoder_tensor_inventory::projection_input_width::ProjectionInputWidth;
use mist_transformer_decoder_tensor_inventory::projection_layout::ProjectionLayout;
use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;
use mist_transformer_decoder_tensor_inventory::projection_weights::ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::rms_norm_layout::RmsNormLayout;
use mist_transformer_decoder_tensor_inventory::rms_norm_weight_form::RmsNormWeightForm;
use mist_transformer_decoder_tensor_inventory::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;
use mist_transformer_decoder_tensor_inventory::shared_delta_net_layout::SharedDeltaNetLayout;
use mist_transformer_decoder_tensor_inventory::swiglu_mlp_layout::SwigluMlpLayout;
use mist_transformer_decoder_tensor_inventory::unquantized_projection_weights::UnquantizedProjectionWeights;

use crate::decoder_layout_fixtures_error::DecoderLayoutFixturesError;
use crate::synthetic_decoder_mlp::SyntheticDecoderMlp;

#[derive(Clone, Copy, Debug)]
pub struct SyntheticDecoderSpec {
    pub embedding_rows: NonZeroU32,
    pub hidden_size: NonZeroU32,
    pub layer_count: NonZeroU32,
    pub full_attention_only: bool,
    pub query_heads: NonZeroU32,
    pub key_value_heads: NonZeroU32,
    pub head_dimension: NonZeroU32,
    pub rotated_dimensions_per_head: NonZeroU32,
    pub linear_query_key_heads: NonZeroU32,
    pub linear_value_heads: NonZeroU32,
    pub linear_query_key_head_dimension: NonZeroU32,
    pub linear_value_head_dimension: NonZeroU32,
    pub linear_convolution_kernel_size: NonZeroU32,
    pub attention_projection_format: ProjectionFormat,
    pub linear_projection_format: ProjectionFormat,
    pub linear_beta_decay_format: ProjectionFormat,
    pub mlp: SyntheticDecoderMlp,
    pub tied_lm_head: bool,
    pub kv_cache_dtype: SafetensorsDtype,
    pub include_ignored_tensor: bool,
}

impl SyntheticDecoderSpec {
    /// # Errors
    ///
    /// Returns [`DecoderLayoutFixturesError::DecoderLayout`] when the synthetic dimensions are invalid.
    pub fn decoder_layout_and_tensor_schemas(
        self,
    ) -> Result<DecoderLayoutAndTensorSchemas, DecoderLayoutFixturesError> {
        let mut consumed_entries = Vec::new();
        let hidden_size = u64::from(self.hidden_size.get());
        let embedding_tensor_name = "model.language_model.embed_tokens.weight".to_owned();

        consumed_entries.push(TensorSchemaEntry::new(
            embedding_tensor_name.clone(),
            vec![u64::from(self.embedding_rows.get()), hidden_size],
            &Bf16Dtype,
        ));

        let attention = AttentionLayout {
            heads: AttentionHeadsLayout::evenly_grouped(
                self.query_heads,
                self.key_value_heads,
                self.head_dimension,
            )
            .map_err(DecoderLayoutFixturesError::DecoderLayout)?,
            rotary_position_embedding: RotaryPositionEmbeddingLayout {
                base: 10_000_000.0,
                rotated_dimensions_per_head: self.rotated_dimensions_per_head,
            },
            kv_cache_dtype: self.kv_cache_dtype,
        };

        let layers = if self.full_attention_only {
            self.full_attention_stack(hidden_size, &mut consumed_entries)?
        } else {
            self.hybrid_stack(hidden_size, &mut consumed_entries)?
        };

        let final_norm_form = if self.full_attention_only {
            RmsNormWeightForm::Scale
        } else {
            RmsNormWeightForm::ZeroCentered
        };
        let final_norm = Self::rms_norm(
            "model.language_model.norm.weight".to_owned(),
            hidden_size,
            final_norm_form,
            &mut consumed_entries,
        );
        let lm_head = if self.tied_lm_head {
            LmHeadLayout::TiedToEmbedding
        } else {
            let lm_head_tensor_name = "lm_head.weight".to_owned();

            consumed_entries.push(TensorSchemaEntry::new(
                lm_head_tensor_name.clone(),
                vec![u64::from(self.embedding_rows.get()), hidden_size],
                &Bf16Dtype,
            ));

            LmHeadLayout::Untied {
                tensor_name: lm_head_tensor_name,
            }
        };

        let ignored_entries = if self.include_ignored_tensor {
            vec![TensorSchemaEntry::new(
                "mtp.norm.weight".to_owned(),
                vec![hidden_size],
                &Bf16Dtype,
            )]
        } else {
            Vec::new()
        };

        Ok(DecoderLayoutAndTensorSchemas {
            decoder_layout: DecoderLayout {
                embedding: EmbeddingLayout {
                    tensor_name: embedding_tensor_name,
                    row_count: self.embedding_rows,
                    width: self.hidden_size,
                },
                attention,
                layers,
                final_norm,
                lm_head,
            },
            tensor_schemas: ConsumedAndIgnoredTensorSchemas {
                consumed: TensorSchema {
                    entries: consumed_entries,
                },
                ignored: TensorSchema {
                    entries: ignored_entries,
                },
            },
        })
    }

    fn f32_rms_norm(
        weight_tensor_name: String,
        width: u64,
        weight_form: RmsNormWeightForm,
        consumed_entries: &mut Vec<TensorSchemaEntry>,
    ) -> RmsNormLayout {
        consumed_entries.push(TensorSchemaEntry::new(
            weight_tensor_name.clone(),
            vec![width],
            &F32Dtype,
        ));

        RmsNormLayout {
            weight_tensor_name,
            weight_form,
            epsilon: 1e-6,
        }
    }

    fn full_attention_layer(
        self,
        layer_prefix: &str,
        gated: bool,
        consumed_entries: &mut Vec<TensorSchemaEntry>,
    ) -> Result<FullAttentionLayout, DecoderLayoutFixturesError> {
        let query_width = NonZeroU32::new(
            self.query_heads
                .get()
                .saturating_mul(self.head_dimension.get())
                .saturating_mul(if gated { 2 } else { 1 }),
        )
        .unwrap_or(NonZeroU32::MIN);
        let key_value_width = NonZeroU32::new(
            self.key_value_heads
                .get()
                .saturating_mul(self.head_dimension.get()),
        )
        .unwrap_or(NonZeroU32::MIN);
        let output_input_width = NonZeroU32::new(
            self.query_heads
                .get()
                .saturating_mul(self.head_dimension.get()),
        )
        .unwrap_or(NonZeroU32::MIN);
        let norm_form = if gated {
            RmsNormWeightForm::ZeroCentered
        } else {
            RmsNormWeightForm::Scale
        };
        let kv_cache_scale_tensors = if self.kv_cache_dtype == SafetensorsDtype::F8E4m3 {
            let key_scale_tensor_name = format!("{layer_prefix}.self_attn.k_scale");
            let value_scale_tensor_name = format!("{layer_prefix}.self_attn.v_scale");

            consumed_entries.push(TensorSchemaEntry::new(
                key_scale_tensor_name.clone(),
                vec![1],
                &F32Dtype,
            ));
            consumed_entries.push(TensorSchemaEntry::new(
                value_scale_tensor_name.clone(),
                vec![1],
                &F32Dtype,
            ));

            KvCacheScaleTensors::Static {
                key_scale_tensor_name,
                value_scale_tensor_name,
            }
        } else {
            KvCacheScaleTensors::Absent
        };

        Ok(FullAttentionLayout {
            query_projection: Self::projection(
                format!("{layer_prefix}.self_attn.q_proj"),
                self.hidden_size,
                query_width,
                self.attention_projection_format,
                consumed_entries,
            )?,
            key_projection: Self::projection(
                format!("{layer_prefix}.self_attn.k_proj"),
                self.hidden_size,
                key_value_width,
                self.attention_projection_format,
                consumed_entries,
            )?,
            value_projection: Self::projection(
                format!("{layer_prefix}.self_attn.v_proj"),
                self.hidden_size,
                key_value_width,
                self.attention_projection_format,
                consumed_entries,
            )?,
            output_projection: Self::projection(
                format!("{layer_prefix}.self_attn.o_proj"),
                output_input_width,
                self.hidden_size,
                self.attention_projection_format,
                consumed_entries,
            )?,
            query_norm: Self::rms_norm(
                format!("{layer_prefix}.self_attn.q_norm.weight"),
                u64::from(self.head_dimension.get()),
                norm_form,
                consumed_entries,
            ),
            key_norm: Self::rms_norm(
                format!("{layer_prefix}.self_attn.k_norm.weight"),
                u64::from(self.head_dimension.get()),
                norm_form,
                consumed_entries,
            ),
            kv_cache_scale_tensors,
        })
    }

    fn full_attention_stack(
        self,
        hidden_size: u64,
        consumed_entries: &mut Vec<TensorSchemaEntry>,
    ) -> Result<DecoderStackLayout, DecoderLayoutFixturesError> {
        let mut full_layers = Vec::new();

        for layer_index in 0..self.layer_count.get() {
            let prefix = format!("model.language_model.layers.{layer_index}");
            let input_norm = Self::rms_norm(
                format!("{prefix}.input_layernorm.weight"),
                hidden_size,
                RmsNormWeightForm::Scale,
                consumed_entries,
            );
            let token_mixer = self.full_attention_layer(&prefix, false, consumed_entries)?;
            let post_attention_norm = Self::rms_norm(
                format!("{prefix}.post_attention_layernorm.weight"),
                hidden_size,
                RmsNormWeightForm::Scale,
                consumed_entries,
            );
            let mlp = self.mlp_layer(&prefix, consumed_entries)?;

            full_layers.push(DecoderLayerLayout {
                input_norm,
                token_mixer,
                post_attention_norm,
                mlp,
            });
        }

        Ok(DecoderStackLayout::FullAttention(full_layers))
    }

    fn gated_delta_net_layer(
        self,
        layer_prefix: &str,
        consumed_entries: &mut Vec<TensorSchemaEntry>,
    ) -> Result<GatedDeltaNetLayout, DecoderLayoutFixturesError> {
        let query_key_width = self
            .linear_query_key_heads
            .get()
            .saturating_mul(self.linear_query_key_head_dimension.get());
        let value_width = NonZeroU32::new(
            self.linear_value_heads
                .get()
                .saturating_mul(self.linear_value_head_dimension.get()),
        )
        .unwrap_or(NonZeroU32::MIN);
        let combined_qkv_width = NonZeroU32::new(
            query_key_width
                .saturating_mul(2)
                .saturating_add(value_width.get()),
        )
        .unwrap_or(NonZeroU32::MIN);
        let convolution_kernel_tensor_name = format!("{layer_prefix}.linear_attn.conv1d.weight");
        let a_log_tensor_name = format!("{layer_prefix}.linear_attn.A_log");
        let dt_bias_tensor_name = format!("{layer_prefix}.linear_attn.dt_bias");

        consumed_entries.push(TensorSchemaEntry::new(
            convolution_kernel_tensor_name.clone(),
            vec![
                u64::from(combined_qkv_width.get()),
                1,
                u64::from(self.linear_convolution_kernel_size.get()),
            ],
            &Bf16Dtype,
        ));
        consumed_entries.push(TensorSchemaEntry::new(
            a_log_tensor_name.clone(),
            vec![u64::from(self.linear_value_heads.get())],
            &F32Dtype,
        ));
        consumed_entries.push(TensorSchemaEntry::new(
            dt_bias_tensor_name.clone(),
            vec![u64::from(self.linear_value_heads.get())],
            &Bf16Dtype,
        ));

        Ok(GatedDeltaNetLayout {
            query_key_value_projection: Self::projection(
                format!("{layer_prefix}.linear_attn.in_proj_qkv"),
                self.hidden_size,
                combined_qkv_width,
                self.linear_projection_format,
                consumed_entries,
            )?,
            output_gate_projection: Self::projection(
                format!("{layer_prefix}.linear_attn.in_proj_z"),
                self.hidden_size,
                value_width,
                self.linear_projection_format,
                consumed_entries,
            )?,
            beta_projection: Self::projection(
                format!("{layer_prefix}.linear_attn.in_proj_b"),
                self.hidden_size,
                self.linear_value_heads,
                self.linear_beta_decay_format,
                consumed_entries,
            )?,
            decay_projection: Self::projection(
                format!("{layer_prefix}.linear_attn.in_proj_a"),
                self.hidden_size,
                self.linear_value_heads,
                self.linear_beta_decay_format,
                consumed_entries,
            )?,
            convolution_kernel_tensor_name,
            a_log_tensor_name,
            dt_bias_tensor_name,
            output_norm: Self::f32_rms_norm(
                format!("{layer_prefix}.linear_attn.norm.weight"),
                u64::from(self.linear_value_head_dimension.get()),
                RmsNormWeightForm::Scale,
                consumed_entries,
            ),
            output_projection: Self::projection(
                format!("{layer_prefix}.linear_attn.out_proj"),
                value_width,
                self.hidden_size,
                self.linear_projection_format,
                consumed_entries,
            )?,
        })
    }

    fn hybrid_stack(
        self,
        hidden_size: u64,
        consumed_entries: &mut Vec<TensorSchemaEntry>,
    ) -> Result<DecoderStackLayout, DecoderLayoutFixturesError> {
        let delta_net = SharedDeltaNetLayout {
            heads: DeltaRuleHeadsLayout::evenly_grouped(
                self.linear_query_key_heads,
                self.linear_query_key_head_dimension,
                self.linear_value_heads,
                self.linear_value_head_dimension,
            )
            .map_err(DecoderLayoutFixturesError::DecoderLayout)?,
            convolution_kernel_size: self.linear_convolution_kernel_size,
            l2_norm_epsilon: 1e-6,
            convolution_state_dtype: SafetensorsDtype::F32,
            delta_rule_state_dtype: SafetensorsDtype::F32,
        };
        let mut hybrid_layers = Vec::new();

        for layer_index in 0..self.layer_count.get() {
            let prefix = format!("model.language_model.layers.{layer_index}");
            let input_norm = Self::rms_norm(
                format!("{prefix}.input_layernorm.weight"),
                hidden_size,
                RmsNormWeightForm::ZeroCentered,
                consumed_entries,
            );
            let is_full_attention = layer_index % 4 == 3;
            let token_mixer = if is_full_attention {
                HybridTokenMixerLayout::GatedFullAttention(self.full_attention_layer(
                    &prefix,
                    true,
                    consumed_entries,
                )?)
            } else {
                HybridTokenMixerLayout::GatedDeltaNet(
                    self.gated_delta_net_layer(&prefix, consumed_entries)?,
                )
            };
            let post_attention_norm = Self::rms_norm(
                format!("{prefix}.post_attention_layernorm.weight"),
                hidden_size,
                RmsNormWeightForm::ZeroCentered,
                consumed_entries,
            );
            let mlp = self.mlp_layer(&prefix, consumed_entries)?;

            hybrid_layers.push(DecoderLayerLayout {
                input_norm,
                token_mixer,
                post_attention_norm,
                mlp,
            });
        }

        Ok(DecoderStackLayout::Hybrid(HybridStackLayout {
            delta_net,
            layers: hybrid_layers,
        }))
    }

    fn mixture_of_experts_layer(
        self,
        layer_prefix: &str,
        consumed_entries: &mut Vec<TensorSchemaEntry>,
    ) -> Result<MlpLayout, DecoderLayoutFixturesError> {
        let SyntheticDecoderMlp::MixtureOfExperts {
            expert_count,
            experts_per_token,
            expert_intermediate_size,
            shared_expert_intermediate_size,
            shared_expert_format,
        } = self.mlp
        else {
            return self.mlp_layer(layer_prefix, consumed_entries);
        };
        let router_tensor_name = format!("{layer_prefix}.mlp.gate.weight");
        let shared_expert_gate_tensor_name =
            format!("{layer_prefix}.mlp.shared_expert_gate.weight");

        consumed_entries.push(TensorSchemaEntry::new(
            router_tensor_name.clone(),
            vec![
                u64::from(expert_count.get()),
                u64::from(self.hidden_size.get()),
            ],
            &Bf16Dtype,
        ));
        consumed_entries.push(TensorSchemaEntry::new(
            shared_expert_gate_tensor_name.clone(),
            vec![1, u64::from(self.hidden_size.get())],
            &Bf16Dtype,
        ));

        let hidden_width = ProjectionInputWidth::of_columns(self.hidden_size);
        let intermediate_width = ProjectionInputWidth::of_columns(expert_intermediate_size);
        let hidden_row_bytes = Self::nvfp4_row_bytes(layer_prefix, hidden_width, self.hidden_size)?;
        let intermediate_row_bytes =
            Self::nvfp4_row_bytes(layer_prefix, intermediate_width, expert_intermediate_size)?;
        let mut experts = Vec::new();

        for expert_index in 0..expert_count.get() {
            let gate = Nvfp4ProjectionWeights::of_module(
                format!("{layer_prefix}.mlp.experts.{expert_index}.gate_proj"),
                Nvfp4WeightGlobalScaleForm::F32OneElement,
            );
            let up = Nvfp4ProjectionWeights::of_module(
                format!("{layer_prefix}.mlp.experts.{expert_index}.up_proj"),
                Nvfp4WeightGlobalScaleForm::F32OneElement,
            );
            let down = Nvfp4ProjectionWeights::of_module(
                format!("{layer_prefix}.mlp.experts.{expert_index}.down_proj"),
                Nvfp4WeightGlobalScaleForm::F32OneElement,
            );

            consumed_entries.extend(gate.consumed_schema_entries(
                u64::from(expert_intermediate_size.get()),
                hidden_row_bytes,
            ));
            consumed_entries.extend(up.consumed_schema_entries(
                u64::from(expert_intermediate_size.get()),
                hidden_row_bytes,
            ));
            consumed_entries.extend(down.consumed_schema_entries(
                u64::from(self.hidden_size.get()),
                intermediate_row_bytes,
            ));

            experts.push(Nvfp4SwigluExpert { gate, up, down });
        }

        let shared_expert = SwigluMlpLayout {
            gate: Self::projection(
                format!("{layer_prefix}.mlp.shared_expert.gate_proj"),
                self.hidden_size,
                shared_expert_intermediate_size,
                shared_expert_format,
                consumed_entries,
            )?,
            up: Self::projection(
                format!("{layer_prefix}.mlp.shared_expert.up_proj"),
                self.hidden_size,
                shared_expert_intermediate_size,
                shared_expert_format,
                consumed_entries,
            )?,
            down: Self::projection(
                format!("{layer_prefix}.mlp.shared_expert.down_proj"),
                shared_expert_intermediate_size,
                self.hidden_size,
                shared_expert_format,
                consumed_entries,
            )?,
        };

        Ok(MlpLayout::MixtureOfExperts(MixtureOfExpertsLayout {
            router_tensor_name,
            experts_per_token,
            expert_widths: ExpertProjectionWidths {
                hidden: hidden_width,
                intermediate: intermediate_width,
            },
            experts,
            shared_expert,
            shared_expert_gate_tensor_name,
        }))
    }

    fn mlp_layer(
        self,
        layer_prefix: &str,
        consumed_entries: &mut Vec<TensorSchemaEntry>,
    ) -> Result<MlpLayout, DecoderLayoutFixturesError> {
        match self.mlp {
            SyntheticDecoderMlp::Swiglu {
                intermediate_size,
                gate_and_up_format,
                down_format,
            } => Ok(MlpLayout::Swiglu(SwigluMlpLayout {
                gate: Self::projection(
                    format!("{layer_prefix}.mlp.gate_proj"),
                    self.hidden_size,
                    intermediate_size,
                    gate_and_up_format,
                    consumed_entries,
                )?,
                up: Self::projection(
                    format!("{layer_prefix}.mlp.up_proj"),
                    self.hidden_size,
                    intermediate_size,
                    gate_and_up_format,
                    consumed_entries,
                )?,
                down: Self::projection(
                    format!("{layer_prefix}.mlp.down_proj"),
                    intermediate_size,
                    self.hidden_size,
                    down_format,
                    consumed_entries,
                )?,
            })),
            SyntheticDecoderMlp::MixtureOfExperts { .. } => {
                self.mixture_of_experts_layer(layer_prefix, consumed_entries)
            }
        }
    }

    fn nvfp4_row_bytes(
        layer_prefix: &str,
        width: ProjectionInputWidth,
        columns: NonZeroU32,
    ) -> Result<Nvfp4RowBytes, DecoderLayoutFixturesError> {
        width.nvfp4_row_bytes().ok_or_else(|| {
            DecoderLayoutFixturesError::DecoderLayout(
                DecoderLayoutError::Nvfp4ProjectionInputNotWholeBlocks {
                    module_name: format!("{layer_prefix}.mlp.experts"),
                    columns,
                    block_element_count: Nvfp4RowBytes::block_element_count(),
                },
            )
        })
    }

    fn projection(
        module_name: String,
        input_columns: NonZeroU32,
        output_width: NonZeroU32,
        format: ProjectionFormat,
        consumed_entries: &mut Vec<TensorSchemaEntry>,
    ) -> Result<ProjectionLayout, DecoderLayoutFixturesError> {
        let weights = match format {
            ProjectionFormat::Unquantized => {
                ProjectionWeights::Unquantized(UnquantizedProjectionWeights {
                    tensor_name: format!("{module_name}.weight"),
                })
            }
            ProjectionFormat::Fp8E4m3PerOutputChannel => {
                ProjectionWeights::Fp8E4m3PerOutputChannel(Fp8E4m3ProjectionWeights::of_module(
                    module_name,
                ))
            }
            ProjectionFormat::Nvfp4(weight_global_scale_form) => ProjectionWeights::Nvfp4(
                Nvfp4ProjectionWeights::of_module(module_name, weight_global_scale_form),
            ),
        };
        let layout = ProjectionLayout {
            weights,
            shape: ProjectionShape {
                input_width: ProjectionInputWidth::of_columns(input_columns),
                output_width,
            },
        };

        consumed_entries.extend(
            layout
                .consumed_schema_entries(&Bf16Dtype)
                .map_err(DecoderLayoutFixturesError::DecoderLayout)?,
        );

        Ok(layout)
    }

    fn rms_norm(
        weight_tensor_name: String,
        width: u64,
        weight_form: RmsNormWeightForm,
        consumed_entries: &mut Vec<TensorSchemaEntry>,
    ) -> RmsNormLayout {
        consumed_entries.push(TensorSchemaEntry::new(
            weight_tensor_name.clone(),
            vec![width],
            &Bf16Dtype,
        ));

        RmsNormLayout {
            weight_tensor_name,
            weight_form,
            epsilon: 1e-6,
        }
    }
}
