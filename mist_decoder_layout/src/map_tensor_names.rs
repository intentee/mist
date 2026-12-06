use crate::decoder_layer_layout::DecoderLayerLayout;
use crate::decoder_layout::DecoderLayout;
use crate::decoder_stack_layout::DecoderStackLayout;
use crate::embedding_layout::EmbeddingLayout;
use crate::fp8_e4m3_projection_tensor_names::Fp8E4m3ProjectionTensorNames;
use crate::fp8_e4m3_projection_weights::Fp8E4m3ProjectionWeights;
use crate::full_attention_layout::FullAttentionLayout;
use crate::gated_delta_net_layout::GatedDeltaNetLayout;
use crate::hybrid_stack_layout::HybridStackLayout;
use crate::hybrid_token_mixer_layout::HybridTokenMixerLayout;
use crate::kv_cache_scale_tensors::KvCacheScaleTensors;
use crate::lm_head_layout::LmHeadLayout;
use crate::low_rank_adaptation::LowRankAdaptation;
use crate::mixture_of_experts_layout::MixtureOfExpertsLayout;
use crate::mlp_layout::MlpLayout;
use crate::nvfp4_projection_tensor_names::Nvfp4ProjectionTensorNames;
use crate::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use crate::nvfp4_swiglu_expert::Nvfp4SwigluExpert;
use crate::projection_adaptation::ProjectionAdaptation;
use crate::projection_layout::ProjectionLayout;
use crate::projection_weights::ProjectionWeights;
use crate::rms_norm_layout::RmsNormLayout;
use crate::swiglu_mlp_layout::SwigluMlpLayout;
use crate::unquantized_projection_weights::UnquantizedProjectionWeights;

pub trait MapTensorNames: Sized {
    /// # Errors
    ///
    /// Returns the error of the first tensor name the mapping rejects.
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError>;
}

impl MapTensorNames for String {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(Self) -> Result<Self, TError>,
    ) -> Result<Self, TError> {
        map(self)
    }
}

impl<TElement: MapTensorNames> MapTensorNames for Vec<TElement> {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        self.into_iter()
            .map(|element| element.with_mapped_tensor_names(map))
            .collect()
    }
}

impl<TContent: MapTensorNames> MapTensorNames for Box<TContent> {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        (*self).with_mapped_tensor_names(map).map(Self::new)
    }
}

impl<TTokenMixer: MapTensorNames> MapTensorNames for DecoderLayerLayout<TTokenMixer> {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .input_norm
                    .with_mapped_tensor_names(map)
                    .map(|input_norm| Self {
                        input_norm,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .token_mixer
                    .with_mapped_tensor_names(map)
                    .map(|token_mixer| Self {
                        token_mixer,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .post_attention_norm
                    .with_mapped_tensor_names(map)
                    .map(|post_attention_norm| Self {
                        post_attention_norm,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .mlp
                    .with_mapped_tensor_names(map)
                    .map(|mlp| Self { mlp, ..value })
            })
    }
}

impl MapTensorNames for DecoderLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .embedding
                    .with_mapped_tensor_names(map)
                    .map(|embedding| Self { embedding, ..value })
            })
            .and_then(|value| {
                value
                    .layers
                    .with_mapped_tensor_names(map)
                    .map(|layers| Self { layers, ..value })
            })
            .and_then(|value| {
                value
                    .final_norm
                    .with_mapped_tensor_names(map)
                    .map(|final_norm| Self {
                        final_norm,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .lm_head
                    .with_mapped_tensor_names(map)
                    .map(|lm_head| Self { lm_head, ..value })
            })
    }
}

impl MapTensorNames for DecoderStackLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::FullAttention(item) => {
                item.with_mapped_tensor_names(map).map(Self::FullAttention)
            }
            Self::Hybrid(item) => item.with_mapped_tensor_names(map).map(Self::Hybrid),
        }
    }
}

impl MapTensorNames for EmbeddingLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self).and_then(|value| {
            value
                .tensor_name
                .with_mapped_tensor_names(map)
                .map(|tensor_name| Self {
                    tensor_name,
                    ..value
                })
        })
    }
}

impl MapTensorNames for Fp8E4m3ProjectionTensorNames {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .weight
                    .with_mapped_tensor_names(map)
                    .map(|weight| Self { weight, ..value })
            })
            .and_then(|value| {
                value
                    .weight_scale
                    .with_mapped_tensor_names(map)
                    .map(|weight_scale| Self {
                        weight_scale,
                        ..value
                    })
            })
    }
}

impl MapTensorNames for Fp8E4m3ProjectionWeights {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .module_name
                    .with_mapped_tensor_names(map)
                    .map(|module_name| Self {
                        module_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .tensor_names
                    .with_mapped_tensor_names(map)
                    .map(|tensor_names| Self {
                        tensor_names,
                        ..value
                    })
            })
    }
}

impl MapTensorNames for FullAttentionLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .query_projection
                    .with_mapped_tensor_names(map)
                    .map(|query_projection| Self {
                        query_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .key_projection
                    .with_mapped_tensor_names(map)
                    .map(|key_projection| Self {
                        key_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .value_projection
                    .with_mapped_tensor_names(map)
                    .map(|value_projection| Self {
                        value_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .output_projection
                    .with_mapped_tensor_names(map)
                    .map(|output_projection| Self {
                        output_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .query_norm
                    .with_mapped_tensor_names(map)
                    .map(|query_norm| Self {
                        query_norm,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .key_norm
                    .with_mapped_tensor_names(map)
                    .map(|key_norm| Self { key_norm, ..value })
            })
            .and_then(|value| {
                value
                    .kv_cache_scale_tensors
                    .with_mapped_tensor_names(map)
                    .map(|kv_cache_scale_tensors| Self {
                        kv_cache_scale_tensors,
                        ..value
                    })
            })
    }
}

impl MapTensorNames for GatedDeltaNetLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .query_key_value_projection
                    .with_mapped_tensor_names(map)
                    .map(|query_key_value_projection| Self {
                        query_key_value_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .output_gate_projection
                    .with_mapped_tensor_names(map)
                    .map(|output_gate_projection| Self {
                        output_gate_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .beta_projection
                    .with_mapped_tensor_names(map)
                    .map(|beta_projection| Self {
                        beta_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .decay_projection
                    .with_mapped_tensor_names(map)
                    .map(|decay_projection| Self {
                        decay_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .convolution_kernel_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|convolution_kernel_tensor_name| Self {
                        convolution_kernel_tensor_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .a_log_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|a_log_tensor_name| Self {
                        a_log_tensor_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .dt_bias_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|dt_bias_tensor_name| Self {
                        dt_bias_tensor_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .output_norm
                    .with_mapped_tensor_names(map)
                    .map(|output_norm| Self {
                        output_norm,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .output_projection
                    .with_mapped_tensor_names(map)
                    .map(|output_projection| Self {
                        output_projection,
                        ..value
                    })
            })
    }
}

impl MapTensorNames for HybridStackLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self).and_then(|value| {
            value
                .layers
                .with_mapped_tensor_names(map)
                .map(|layers| Self { layers, ..value })
        })
    }
}

impl MapTensorNames for HybridTokenMixerLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::GatedDeltaNet(item) => {
                item.with_mapped_tensor_names(map).map(Self::GatedDeltaNet)
            }
            Self::GatedFullAttention(item) => item
                .with_mapped_tensor_names(map)
                .map(Self::GatedFullAttention),
        }
    }
}

impl MapTensorNames for KvCacheScaleTensors {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::Absent => Ok(Self::Absent),
            Self::Static {
                key_scale_tensor_name,
                value_scale_tensor_name,
            } => key_scale_tensor_name
                .with_mapped_tensor_names(map)
                .and_then(|key_scale_tensor_name| {
                    value_scale_tensor_name.with_mapped_tensor_names(map).map(
                        |value_scale_tensor_name| Self::Static {
                            key_scale_tensor_name,
                            value_scale_tensor_name,
                        },
                    )
                }),
        }
    }
}

impl MapTensorNames for LmHeadLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::NotInModel => Ok(Self::NotInModel),
            Self::TiedToEmbedding => Ok(Self::TiedToEmbedding),
            Self::Untied { tensor_name } => tensor_name
                .with_mapped_tensor_names(map)
                .map(|tensor_name| Self::Untied { tensor_name }),
        }
    }
}

impl MapTensorNames for LowRankAdaptation {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .down_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|down_tensor_name| Self {
                        down_tensor_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .up_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|up_tensor_name| Self {
                        up_tensor_name,
                        ..value
                    })
            })
    }
}

impl MapTensorNames for MixtureOfExpertsLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .router_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|router_tensor_name| Self {
                        router_tensor_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .experts
                    .with_mapped_tensor_names(map)
                    .map(|experts| Self { experts, ..value })
            })
            .and_then(|value| {
                value
                    .shared_expert
                    .with_mapped_tensor_names(map)
                    .map(|shared_expert| Self {
                        shared_expert,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .shared_expert_gate_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|shared_expert_gate_tensor_name| Self {
                        shared_expert_gate_tensor_name,
                        ..value
                    })
            })
    }
}

impl MapTensorNames for MlpLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::MixtureOfExperts(item) => item
                .with_mapped_tensor_names(map)
                .map(Self::MixtureOfExperts),
            Self::Swiglu(item) => item.with_mapped_tensor_names(map).map(Self::Swiglu),
        }
    }
}

impl MapTensorNames for Nvfp4ProjectionTensorNames {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .packed
                    .with_mapped_tensor_names(map)
                    .map(|packed| Self { packed, ..value })
            })
            .and_then(|value| {
                value
                    .block_scale
                    .with_mapped_tensor_names(map)
                    .map(|block_scale| Self {
                        block_scale,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .weight_global_scale
                    .with_mapped_tensor_names(map)
                    .map(|weight_global_scale| Self {
                        weight_global_scale,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .input_global_scale
                    .with_mapped_tensor_names(map)
                    .map(|input_global_scale| Self {
                        input_global_scale,
                        ..value
                    })
            })
    }
}

impl MapTensorNames for Nvfp4ProjectionWeights {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .module_name
                    .with_mapped_tensor_names(map)
                    .map(|module_name| Self {
                        module_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .tensor_names
                    .with_mapped_tensor_names(map)
                    .map(|tensor_names| Self {
                        tensor_names,
                        ..value
                    })
            })
    }
}

impl MapTensorNames for Nvfp4SwigluExpert {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .gate
                    .with_mapped_tensor_names(map)
                    .map(|gate| Self { gate, ..value })
            })
            .and_then(|value| {
                value
                    .up
                    .with_mapped_tensor_names(map)
                    .map(|up| Self { up, ..value })
            })
            .and_then(|value| {
                value
                    .down
                    .with_mapped_tensor_names(map)
                    .map(|down| Self { down, ..value })
            })
    }
}

impl MapTensorNames for ProjectionAdaptation {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::LowRank(item) => item.with_mapped_tensor_names(map).map(Self::LowRank),
            Self::Unadapted => Ok(Self::Unadapted),
        }
    }
}

impl MapTensorNames for ProjectionLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self).and_then(|value| {
            value
                .weights
                .with_mapped_tensor_names(map)
                .map(|weights| Self { weights, ..value })
        })
    }
}

impl MapTensorNames for ProjectionWeights {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::Fp8E4m3PerOutputChannel(item) => item
                .with_mapped_tensor_names(map)
                .map(Self::Fp8E4m3PerOutputChannel),
            Self::Nvfp4(item) => item.with_mapped_tensor_names(map).map(Self::Nvfp4),
            Self::Unquantized(item) => item.with_mapped_tensor_names(map).map(Self::Unquantized),
        }
    }
}

impl MapTensorNames for RmsNormLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self).and_then(|value| {
            value
                .weight_tensor_name
                .with_mapped_tensor_names(map)
                .map(|weight_tensor_name| Self {
                    weight_tensor_name,
                    ..value
                })
        })
    }
}

impl MapTensorNames for SwigluMlpLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .gate
                    .with_mapped_tensor_names(map)
                    .map(|gate| Self { gate, ..value })
            })
            .and_then(|value| {
                value
                    .up
                    .with_mapped_tensor_names(map)
                    .map(|up| Self { up, ..value })
            })
            .and_then(|value| {
                value
                    .down
                    .with_mapped_tensor_names(map)
                    .map(|down| Self { down, ..value })
            })
    }
}

impl MapTensorNames for UnquantizedProjectionWeights {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|tensor_name| Self {
                        tensor_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .adaptation
                    .with_mapped_tensor_names(map)
                    .map(|adaptation| Self {
                        adaptation,
                        ..value
                    })
            })
    }
}
