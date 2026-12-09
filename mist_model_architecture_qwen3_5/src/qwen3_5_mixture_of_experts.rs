use std::iter;
use std::num::NonZeroU32;

use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension::DecoderLayoutDimension;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension_value::DecoderLayoutDimensionValue;
use mist_transformer_decoder_tensor_inventory::expert_projection_widths::ExpertProjectionWidths;
use mist_transformer_decoder_tensor_inventory::layout_with_schema_entries::LayoutWithSchemaEntries;
use mist_transformer_decoder_tensor_inventory::mixture_of_experts_layout::MixtureOfExpertsLayout;
use mist_transformer_decoder_tensor_inventory::mlp_layout::MlpLayout;
use mist_transformer_decoder_tensor_inventory::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::nvfp4_swiglu_expert::Nvfp4SwigluExpert;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_transformer_decoder_tensor_inventory::projection_adaptation::ProjectionAdaptation;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;
use mist_transformer_decoder_tensor_inventory::projection_input_width::ProjectionInputWidth;
use mist_transformer_decoder_tensor_inventory::projection_layout::ProjectionLayout;
use mist_transformer_decoder_tensor_inventory::swiglu_mlp_layout::SwigluMlpLayout;

use crate::constants::EXPERTS_MODULE_PATH;
use crate::constants::ROUTER_MODULE_PATH;
use crate::constants::SHARED_EXPERT_GATE_MODULE_PATH;
use crate::constants::SHARED_EXPERT_MODULE_PATH;
use crate::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use crate::qwen3_5_layer_modules::Qwen3_5LayerModules;
use crate::qwen3_5_swiglu_projection_paths::Qwen3_5SwigluProjectionPaths;

struct LayerInvariantExpertLayout {
    expert_count: NonZeroU32,
    experts_per_token: NonZeroU32,
    expert_hidden_row_bytes: Nvfp4RowBytes,
    expert_intermediate_row_bytes: Nvfp4RowBytes,
    projection_paths_of_each_expert: Vec<Qwen3_5SwigluProjectionPaths>,
    shared_expert_widths: ExpertProjectionWidths,
    shared_expert_projection_paths: Qwen3_5SwigluProjectionPaths,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen3_5MixtureOfExperts {
    pub expert_count: u64,
    pub experts_per_token: u64,
    pub expert_intermediate_size: u64,
    pub shared_expert_intermediate_size: u64,
    pub expert_nvfp4_weight_global_scale_form: Nvfp4WeightGlobalScaleForm,
    pub shared_expert_format: ProjectionFormat,
}

impl Qwen3_5MixtureOfExperts {
    pub(crate) fn mlp_of_each_layer(
        &self,
        modules_of_each_layer: &[Qwen3_5LayerModules<'_>],
        hidden: ProjectionInputWidth,
    ) -> Result<Vec<LayoutWithSchemaEntries<MlpLayout>>, Qwen3_5ArchitectureError> {
        self.layer_invariant_expert_layout(hidden)
            .and_then(|layer_invariant_expert_layout| {
                modules_of_each_layer
                    .iter()
                    .map(|modules| self.layer(&layer_invariant_expert_layout, modules))
                    .collect()
            })
    }

    fn expert_input_row_bytes(
        dimension: DecoderLayoutDimension,
        input_width: ProjectionInputWidth,
    ) -> Result<Nvfp4RowBytes, Qwen3_5ArchitectureError> {
        let columns = input_width.columns();
        let block_element_count = Nvfp4RowBytes::block_element_count();

        input_width.nvfp4_row_bytes().ok_or(
            Qwen3_5ArchitectureError::Nvfp4ExpertInputNotWholeBlocks {
                dimension,
                columns,
                block_element_count,
            },
        )
    }

    fn layer(
        &self,
        LayerInvariantExpertLayout {
            expert_count,
            experts_per_token,
            expert_hidden_row_bytes,
            expert_intermediate_row_bytes,
            projection_paths_of_each_expert,
            shared_expert_widths,
            shared_expert_projection_paths:
                Qwen3_5SwigluProjectionPaths {
                    gate: shared_gate_path,
                    up: shared_up_path,
                    down: shared_down_path,
                },
        }: &LayerInvariantExpertLayout,
        modules: &Qwen3_5LayerModules<'_>,
    ) -> Result<LayoutWithSchemaEntries<MlpLayout>, Qwen3_5ArchitectureError> {
        let unquantized_dtype = modules.unquantized_projection_dtype;
        let expert_widths = ExpertProjectionWidths {
            hidden: ProjectionInputWidth::of_nvfp4_row_bytes(*expert_hidden_row_bytes),
            intermediate: ProjectionInputWidth::of_nvfp4_row_bytes(*expert_intermediate_row_bytes),
        };
        let hidden = u64::from(expert_hidden_row_bytes.columns().get());
        let expert_intermediate = u64::from(expert_intermediate_row_bytes.columns().get());
        let router_tensor_name = modules.unquantized_tensor_name(ROUTER_MODULE_PATH);
        let shared_expert_gate_tensor_name =
            modules.unquantized_tensor_name(SHARED_EXPERT_GATE_MODULE_PATH);
        let shared_expert_projection = |path: &str, shape| ProjectionLayout {
            weights: modules.projection_weights(path, self.shared_expert_format, || {
                ProjectionAdaptation::Unadapted
            }),
            shape,
        };
        let shared_expert = SwigluMlpLayout {
            gate: shared_expert_projection(
                shared_gate_path,
                shared_expert_widths.gate_or_up_shape(),
            ),
            up: shared_expert_projection(shared_up_path, shared_expert_widths.gate_or_up_shape()),
            down: shared_expert_projection(shared_down_path, shared_expert_widths.down_shape()),
        };
        let experts: Vec<Nvfp4SwigluExpert> = projection_paths_of_each_expert
            .iter()
            .map(
                |Qwen3_5SwigluProjectionPaths {
                     gate: gate_path,
                     up: up_path,
                     down: down_path,
                 }| {
                    let expert_projection = |path: &str| {
                        Nvfp4ProjectionWeights::of_module(
                            modules.module_name(path),
                            self.expert_nvfp4_weight_global_scale_form,
                        )
                    };

                    Nvfp4SwigluExpert {
                        gate: expert_projection(gate_path),
                        up: expert_projection(up_path),
                        down: expert_projection(down_path),
                    }
                },
            )
            .collect();
        let shared_expert_schema_entries =
            modules.consumed_schema_entries_of_projections(&shared_expert.projections());

        shared_expert_schema_entries.map(|shared_expert_schema_entries| {
            let schema_entries = iter::once(TensorSchemaEntry::new(
                router_tensor_name.clone(),
                vec![u64::from(expert_count.get()), hidden],
                unquantized_dtype,
            ))
            .chain(
                experts
                    .iter()
                    .flat_map(|Nvfp4SwigluExpert { gate, up, down }| {
                        gate.consumed_schema_entries(expert_intermediate, *expert_hidden_row_bytes)
                            .into_iter()
                            .chain(up.consumed_schema_entries(
                                expert_intermediate,
                                *expert_hidden_row_bytes,
                            ))
                            .chain(
                                down.consumed_schema_entries(
                                    hidden,
                                    *expert_intermediate_row_bytes,
                                ),
                            )
                    }),
            )
            .chain(shared_expert_schema_entries)
            .chain(iter::once(TensorSchemaEntry::new(
                shared_expert_gate_tensor_name.clone(),
                vec![1, hidden],
                unquantized_dtype,
            )))
            .collect();

            LayoutWithSchemaEntries {
                layout: MlpLayout::MixtureOfExperts(MixtureOfExpertsLayout {
                    router_tensor_name,
                    experts_per_token: *experts_per_token,
                    expert_widths,
                    experts,
                    shared_expert,
                    shared_expert_gate_tensor_name,
                }),
                schema_entries,
            }
        })
    }

    fn layer_invariant_expert_layout(
        &self,
        hidden: ProjectionInputWidth,
    ) -> Result<LayerInvariantExpertLayout, Qwen3_5ArchitectureError> {
        DecoderLayoutDimensionValue::non_zero_u32s([
            DecoderLayoutDimensionValue {
                dimension: DecoderLayoutDimension::ExpertCount,
                value: self.expert_count,
            },
            DecoderLayoutDimensionValue {
                dimension: DecoderLayoutDimension::ExpertsPerToken,
                value: self.experts_per_token,
            },
            DecoderLayoutDimensionValue {
                dimension: DecoderLayoutDimension::ExpertIntermediateWidth,
                value: self.expert_intermediate_size,
            },
            DecoderLayoutDimensionValue {
                dimension: DecoderLayoutDimension::SharedExpertIntermediateWidth,
                value: self.shared_expert_intermediate_size,
            },
        ])
        .map_err(Qwen3_5ArchitectureError::DecoderLayoutInvalid)
        .and_then(
            |[
                expert_count,
                experts_per_token,
                expert_intermediate_width,
                shared_expert_intermediate_width,
            ]| {
                (experts_per_token <= expert_count)
                    .then_some(hidden)
                    .ok_or(Qwen3_5ArchitectureError::ExpertsPerTokenPastExpertCount {
                        experts_per_token,
                        expert_count,
                    })
                    .and_then(|hidden| {
                        Self::expert_input_row_bytes(DecoderLayoutDimension::HiddenWidth, hidden)
                    })
                    .and_then(|expert_hidden_row_bytes| {
                        Self::expert_input_row_bytes(
                            DecoderLayoutDimension::ExpertIntermediateWidth,
                            ProjectionInputWidth::of_columns(expert_intermediate_width),
                        )
                        .map(|expert_intermediate_row_bytes| {
                            LayerInvariantExpertLayout {
                                expert_count,
                                experts_per_token,
                                expert_hidden_row_bytes,
                                expert_intermediate_row_bytes,
                                projection_paths_of_each_expert: (0..expert_count.get())
                                    .map(|expert_index| {
                                        Qwen3_5SwigluProjectionPaths::of_module(&format!(
                                            "{EXPERTS_MODULE_PATH}.{expert_index}"
                                        ))
                                    })
                                    .collect(),
                                shared_expert_widths: ExpertProjectionWidths {
                                    hidden,
                                    intermediate: ProjectionInputWidth::of_columns(
                                        shared_expert_intermediate_width,
                                    ),
                                },
                                shared_expert_projection_paths:
                                    Qwen3_5SwigluProjectionPaths::of_module(
                                        SHARED_EXPERT_MODULE_PATH,
                                    ),
                            }
                        })
                    })
            },
        )
    }
}
