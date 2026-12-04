use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::num::NonZeroU32;

use mist_decoder_layout::decoder_layer_layout::DecoderLayerLayout;
use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_decoder_layout::decoder_stack_layout::DecoderStackLayout;
use mist_decoder_layout::full_attention_layout::FullAttentionLayout;
use mist_decoder_layout::hybrid_stack_layout::HybridStackLayout;
use mist_decoder_layout::hybrid_token_mixer_layout::HybridTokenMixerLayout;
use mist_decoder_layout::kv_cache_scale_tensors::KvCacheScaleTensors;
use mist_decoder_layout::mlp_layout::MlpLayout;
use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_decoder_layout::swiglu_mlp_layout::SwigluMlpLayout;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::kv_cache_scales::KvCacheScales;
use crate::layer_quantization_plan::LayerQuantizationPlan;
use crate::projection_conversion::ProjectionConversion;
use crate::projections_reading_one_input::ProjectionsReadingOneInput;
use crate::quantization_plan_error::QuantizationPlanError;
use crate::quantized_projection::QuantizedProjection;
use crate::quantized_projection_target::QuantizedProjectionTarget;

struct TokenMixerQuantizationPlan {
    input: ProjectionsReadingOneInput,
    output_projection_input: ProjectionsReadingOneInput,
    kv_cache_scales: KvCacheScales,
}

#[derive(Clone, Debug)]
pub struct QuantizationPlan {
    pub source_layout: DecoderLayout,
    pub target_layout: DecoderLayout,
    pub layers: Vec<LayerQuantizationPlan>,
    pub copied_tensors: Vec<TensorSchemaEntry>,
    pub target_schema: TensorSchema,
}

impl QuantizationPlan {
    /// # Errors
    ///
    /// Returns the [`QuantizationPlanError`] of architectures without layouts or schemas, of layouts that do not pair layer by layer and projection by projection, or of tensors that are neither quantized nor copied.
    pub fn of_architectures(
        source: &dyn ModelArchitecture,
        target: &dyn ModelArchitecture,
    ) -> Result<Self, QuantizationPlanError> {
        source
            .checked_decoder_layout()
            .ok_or(QuantizationPlanError::SourceDecoderLayoutNotDerivable)
            .and_then(|source_layout| {
                target
                    .checked_decoder_layout()
                    .ok_or(QuantizationPlanError::TargetDecoderLayoutNotDerivable)
                    .and_then(|target_layout| {
                        source
                            .checked_consumed_tensor_schema()
                            .ok_or(QuantizationPlanError::SourceSchemaNotDerivable)
                            .and_then(|source_schema| {
                                target
                                    .checked_consumed_tensor_schema()
                                    .ok_or(QuantizationPlanError::TargetSchemaNotDerivable)
                                    .and_then(|target_schema| {
                                        Self::layer_plans(
                                            &source_layout.layers,
                                            &target_layout.layers,
                                        )
                                        .and_then(
                                            |layers| {
                                                Self::copied_tensors(
                                                    &layers,
                                                    &source_schema,
                                                    &target_schema,
                                                )
                                                .map(|copied_tensors| Self {
                                                    source_layout,
                                                    target_layout,
                                                    layers,
                                                    copied_tensors,
                                                    target_schema,
                                                })
                                            },
                                        )
                                    })
                            })
                    })
            })
    }

    fn copied_tensors(
        layers: &[LayerQuantizationPlan],
        TensorSchema {
            entries: source_schema_entries,
        }: &TensorSchema,
        TensorSchema {
            entries: target_schema_entries,
        }: &TensorSchema,
    ) -> Result<Vec<TensorSchemaEntry>, QuantizationPlanError> {
        let quantized_projections = layers.iter().flat_map(
            |LayerQuantizationPlan {
                 token_mixer_input,
                 token_mixer_output_projection_input,
                 gate_and_up_projection_input,
                 down_projection_input,
                 ..
             }| {
                [
                    token_mixer_input,
                    token_mixer_output_projection_input,
                    gate_and_up_projection_input,
                    down_projection_input,
                ]
                .into_iter()
                .flat_map(|ProjectionsReadingOneInput { projections, .. }| projections)
            },
        );
        let quantized_sources: BTreeSet<&str> = quantized_projections
            .clone()
            .map(
                |QuantizedProjection {
                     source_weight_tensor_name,
                     ..
                 }| source_weight_tensor_name.as_str(),
            )
            .collect();
        let produced_targets = Self::produced_target_names(layers, quantized_projections);
        let source_entries: BTreeMap<&str, &TensorSchemaEntry> = source_schema_entries
            .iter()
            .map(|entry| (entry.name.as_str(), entry))
            .collect();

        target_schema_entries
            .iter()
            .filter(|TensorSchemaEntry { name, .. }| !produced_targets.contains(name))
            .map(|entry| {
                source_entries
                    .get(entry.name.as_str())
                    .ok_or_else(|| QuantizationPlanError::TargetTensorWithoutSource {
                        name: entry.name.clone(),
                    })
                    .and_then(
                        |TensorSchemaEntry {
                             shape: source_shape,
                             dtype: source_dtype,
                             ..
                         }| {
                            (*source_shape == entry.shape
                                && source_dtype.safetensors_dtype()
                                    == entry.dtype.safetensors_dtype())
                            .then(|| entry.clone())
                            .ok_or_else(|| QuantizationPlanError::CopiedTensorDiffersFromSource {
                                name: entry.name.clone(),
                            })
                        },
                    )
            })
            .collect::<Result<Vec<TensorSchemaEntry>, QuantizationPlanError>>()
            .and_then(|copied_tensors| {
                let copied_names: BTreeSet<&str> = copied_tensors
                    .iter()
                    .map(|TensorSchemaEntry { name, .. }| name.as_str())
                    .collect();

                source_schema_entries
                    .iter()
                    .find(|TensorSchemaEntry { name, .. }| {
                        !copied_names.contains(name.as_str())
                            && !quantized_sources.contains(name.as_str())
                    })
                    .map_or(Ok(copied_tensors), |TensorSchemaEntry { name, .. }| {
                        Err(QuantizationPlanError::SourceTensorUnused { name: name.clone() })
                    })
            })
    }

    fn full_attention_token_mixer(
        layer_index: usize,
        FullAttentionLayout {
            query_projection: source_query_projection,
            key_projection: source_key_projection,
            value_projection: source_value_projection,
            output_projection: source_output_projection,
            kv_cache_scale_tensors: source_kv_cache_scale_tensors,
            ..
        }: &FullAttentionLayout,
        FullAttentionLayout {
            query_projection: target_query_projection,
            key_projection: target_key_projection,
            value_projection: target_value_projection,
            output_projection: target_output_projection,
            kv_cache_scale_tensors: target_kv_cache_scale_tensors,
            ..
        }: &FullAttentionLayout,
    ) -> Result<TokenMixerQuantizationPlan, QuantizationPlanError> {
        let kv_cache_scales = match (source_kv_cache_scale_tensors, target_kv_cache_scale_tensors) {
            (KvCacheScaleTensors::Absent, KvCacheScaleTensors::Absent) => Ok(KvCacheScales::Absent),
            (
                KvCacheScaleTensors::Absent,
                KvCacheScaleTensors::Static {
                    key_scale_tensor_name,
                    value_scale_tensor_name,
                },
            ) => Ok(KvCacheScales::Static {
                key_scale_tensor_name: key_scale_tensor_name.clone(),
                value_scale_tensor_name: value_scale_tensor_name.clone(),
            }),
            (KvCacheScaleTensors::Static { .. }, _) => {
                Err(QuantizationPlanError::SourceKvCacheAlreadyScaled { layer_index })
            }
        }?;

        Self::projections_reading_one_input(
            source_query_projection.shape.input_width,
            &[
                source_query_projection,
                source_key_projection,
                source_value_projection,
            ],
            &[
                target_query_projection,
                target_key_projection,
                target_value_projection,
            ],
        )
        .and_then(|input| {
            Self::projections_reading_one_input(
                source_output_projection.shape.input_width,
                &[source_output_projection],
                &[target_output_projection],
            )
            .map(|output_projection_input| TokenMixerQuantizationPlan {
                input,
                output_projection_input,
                kv_cache_scales,
            })
        })
    }

    fn hybrid_stack_token_mixer(
        layer_index: usize,
        source: &HybridTokenMixerLayout,
        target: &HybridTokenMixerLayout,
    ) -> Result<TokenMixerQuantizationPlan, QuantizationPlanError> {
        match (source, target) {
            (
                HybridTokenMixerLayout::GatedDeltaNet(source),
                HybridTokenMixerLayout::GatedDeltaNet(target),
            ) => Self::projections_reading_one_input(
                source.query_key_value_projection.shape.input_width,
                &[
                    &source.query_key_value_projection,
                    &source.output_gate_projection,
                    &source.beta_projection,
                    &source.decay_projection,
                ],
                &[
                    &target.query_key_value_projection,
                    &target.output_gate_projection,
                    &target.beta_projection,
                    &target.decay_projection,
                ],
            )
            .and_then(|input| {
                Self::projections_reading_one_input(
                    source.output_projection.shape.input_width,
                    &[&source.output_projection],
                    &[&target.output_projection],
                )
                .map(|output_projection_input| TokenMixerQuantizationPlan {
                    input,
                    output_projection_input,
                    kv_cache_scales: KvCacheScales::Absent,
                })
            }),
            (
                HybridTokenMixerLayout::GatedFullAttention(source),
                HybridTokenMixerLayout::GatedFullAttention(target),
            ) => Self::full_attention_token_mixer(layer_index, source, target),
            (
                HybridTokenMixerLayout::GatedDeltaNet(_),
                HybridTokenMixerLayout::GatedFullAttention(_),
            )
            | (
                HybridTokenMixerLayout::GatedFullAttention(_),
                HybridTokenMixerLayout::GatedDeltaNet(_),
            ) => Err(QuantizationPlanError::TokenMixerKindsDiffer { layer_index }),
        }
    }

    fn layer_plan<TTokenMixer>(
        layer_index: usize,
        DecoderLayerLayout {
            token_mixer: source_token_mixer,
            mlp: source_mlp,
            ..
        }: &DecoderLayerLayout<TTokenMixer>,
        DecoderLayerLayout {
            token_mixer: target_token_mixer,
            mlp: target_mlp,
            ..
        }: &DecoderLayerLayout<TTokenMixer>,
        token_mixer: fn(
            usize,
            &TTokenMixer,
            &TTokenMixer,
        ) -> Result<TokenMixerQuantizationPlan, QuantizationPlanError>,
    ) -> Result<LayerQuantizationPlan, QuantizationPlanError> {
        match (source_mlp, target_mlp) {
            (
                MlpLayout::Swiglu(SwigluMlpLayout {
                    gate: source_gate,
                    up: source_up,
                    down: source_down,
                }),
                MlpLayout::Swiglu(SwigluMlpLayout {
                    gate: target_gate,
                    up: target_up,
                    down: target_down,
                }),
            ) => token_mixer(layer_index, source_token_mixer, target_token_mixer).and_then(
                |TokenMixerQuantizationPlan {
                     input,
                     output_projection_input,
                     kv_cache_scales,
                 }| {
                    Self::projections_reading_one_input(
                        source_gate.shape.input_width,
                        &[source_gate, source_up],
                        &[target_gate, target_up],
                    )
                    .and_then(|gate_and_up_projection_input| {
                        Self::projections_reading_one_input(
                            source_down.shape.input_width,
                            &[source_down],
                            &[target_down],
                        )
                        .map(|down_projection_input| {
                            LayerQuantizationPlan {
                                layer_index,
                                token_mixer_input: input,
                                token_mixer_output_projection_input: output_projection_input,
                                gate_and_up_projection_input,
                                down_projection_input,
                                kv_cache_scales,
                            }
                        })
                    })
                },
            ),
            (MlpLayout::MixtureOfExperts(_), _) | (_, MlpLayout::MixtureOfExperts(_)) => {
                Err(QuantizationPlanError::MixtureOfExpertsLayerUnsupported { layer_index })
            }
        }
    }

    fn layer_plans(
        source: &DecoderStackLayout,
        target: &DecoderStackLayout,
    ) -> Result<Vec<LayerQuantizationPlan>, QuantizationPlanError> {
        match (source, target) {
            (
                DecoderStackLayout::FullAttention(source),
                DecoderStackLayout::FullAttention(target),
            ) => Self::source_and_target_layer_plans(
                source,
                target,
                Self::full_attention_token_mixer,
            ),
            (
                DecoderStackLayout::Hybrid(HybridStackLayout { layers: source, .. }),
                DecoderStackLayout::Hybrid(HybridStackLayout { layers: target, .. }),
            ) => {
                Self::source_and_target_layer_plans(source, target, Self::hybrid_stack_token_mixer)
            }
            (DecoderStackLayout::FullAttention(_), DecoderStackLayout::Hybrid(_))
            | (DecoderStackLayout::Hybrid(_), DecoderStackLayout::FullAttention(_)) => {
                Err(QuantizationPlanError::DecoderStackKindsDiffer)
            }
        }
    }

    fn produced_target_names<'plan>(
        layers: &'plan [LayerQuantizationPlan],
        quantized_projections: impl Iterator<Item = &'plan QuantizedProjection>,
    ) -> BTreeSet<String> {
        quantized_projections
            .flat_map(|QuantizedProjection { target, .. }| match target {
                QuantizedProjectionTarget::Fp8E4m3PerOutputChannel(weights) => {
                    vec![
                        weights.weight_tensor_name(),
                        weights.weight_scale_tensor_name(),
                    ]
                }
                QuantizedProjectionTarget::Nvfp4(weights) => vec![
                    weights.packed_tensor_name(),
                    weights.block_scale_tensor_name(),
                    weights.global_scale_tensor_name(),
                    weights.input_global_scale_tensor_name(),
                ],
            })
            .chain(layers.iter().flat_map(
                |LayerQuantizationPlan {
                     kv_cache_scales, ..
                 }| match kv_cache_scales {
                    KvCacheScales::Absent => Vec::new(),
                    KvCacheScales::Static {
                        key_scale_tensor_name,
                        value_scale_tensor_name,
                    } => vec![
                        key_scale_tensor_name.clone(),
                        value_scale_tensor_name.clone(),
                    ],
                },
            ))
            .collect()
    }

    fn projections_reading_one_input(
        input_width: NonZeroU32,
        sources: &[&ProjectionLayout],
        targets: &[&ProjectionLayout],
    ) -> Result<ProjectionsReadingOneInput, QuantizationPlanError> {
        sources
            .iter()
            .zip(targets)
            .map(|(source, target)| ProjectionConversion::of_layouts(source, target))
            .collect::<Result<Vec<ProjectionConversion>, QuantizationPlanError>>()
            .map(|pairings| ProjectionsReadingOneInput {
                input_width,
                projections: pairings
                    .into_iter()
                    .filter_map(|pairing| match pairing {
                        ProjectionConversion::Copied => None,
                        ProjectionConversion::Quantized(projection) => Some(projection),
                    })
                    .collect::<Vec<QuantizedProjection>>(),
            })
    }

    fn source_and_target_layer_plans<TTokenMixer>(
        source: &[DecoderLayerLayout<TTokenMixer>],
        target: &[DecoderLayerLayout<TTokenMixer>],
        token_mixer: fn(
            usize,
            &TTokenMixer,
            &TTokenMixer,
        ) -> Result<TokenMixerQuantizationPlan, QuantizationPlanError>,
    ) -> Result<Vec<LayerQuantizationPlan>, QuantizationPlanError> {
        if source.len() == target.len() {
            source
                .iter()
                .zip(target)
                .enumerate()
                .map(|(layer_index, (source, target))| {
                    Self::layer_plan(layer_index, source, target, token_mixer)
                })
                .collect()
        } else {
            Err(QuantizationPlanError::LayerCountsDiffer {
                source_layer_count: source.len(),
                target_layer_count: target.len(),
            })
        }
    }
}
