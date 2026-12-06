use std::iter;
use std::num::NonZeroU32;

use mist_decoder_layout::checked_layout_dimensions::checked_layout_dimensions;
use mist_decoder_layout::layout_with_schema_entries::LayoutWithSchemaEntries;
use mist_decoder_layout::mixture_of_experts_layout::MixtureOfExpertsLayout;
use mist_decoder_layout::mlp_layout::MlpLayout;
use mist_decoder_layout::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_decoder_layout::nvfp4_swiglu_expert::Nvfp4SwigluExpert;
use mist_decoder_layout::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_decoder_layout::projection_format::ProjectionFormat;
use mist_decoder_layout::projection_input_width::ProjectionInputWidth;
use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_decoder_layout::projection_shape::ProjectionShape;
use mist_decoder_layout::swiglu_mlp_layout::SwigluMlpLayout;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use mist_model_architecture_qwen3_5::qwen3_5_layer_modules::Qwen3_5LayerModules;
use mist_model_architecture_qwen3_5::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;

use crate::constants::EXPERTS_MODULE_PATH;
use crate::constants::ROUTER_MODULE_PATH;
use crate::constants::SHARED_EXPERT_GATE_MODULE_PATH;
use crate::constants::SHARED_EXPERT_MODULE_PATH;
use crate::swiglu_projection_paths::SwigluProjectionPaths;

struct LayerInvariantExpertLayout {
    expert_count: NonZeroU32,
    experts_per_token: NonZeroU32,
    expert_gate_or_up_shape: ProjectionShape,
    expert_down_shape: ProjectionShape,
    expert_gate_or_up_row_bytes: Nvfp4RowBytes,
    expert_down_row_bytes: Nvfp4RowBytes,
    projection_paths_of_each_expert: Vec<SwigluProjectionPaths>,
    shared_expert_gate_or_up_shape: ProjectionShape,
    shared_expert_down_shape: ProjectionShape,
    shared_expert_projection_paths: SwigluProjectionPaths,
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
    fn checked_layer_invariant_expert_layout(
        &self,
        hidden: ProjectionInputWidth,
    ) -> Option<LayerInvariantExpertLayout> {
        checked_layout_dimensions([
            Some(self.expert_count),
            Some(self.experts_per_token),
            Some(self.expert_intermediate_size),
            Some(self.shared_expert_intermediate_size),
        ])
        .filter(|[expert_count, experts_per_token, ..]| experts_per_token <= expert_count)
        .and_then(
            |[
                expert_count,
                experts_per_token,
                expert_intermediate_width,
                shared_expert_intermediate_width,
            ]| {
                let expert_gate_or_up_shape =
                    ProjectionShape::of_input(hidden, expert_intermediate_width);
                let expert_down_shape = ProjectionShape::of_input(
                    ProjectionInputWidth::of_width(expert_intermediate_width),
                    hidden.width(),
                );

                expert_gate_or_up_shape
                    .input_nvfp4_row_bytes()
                    .zip(expert_down_shape.input_nvfp4_row_bytes())
                    .map(|(expert_gate_or_up_row_bytes, expert_down_row_bytes)| {
                        LayerInvariantExpertLayout {
                            expert_count,
                            experts_per_token,
                            expert_gate_or_up_shape,
                            expert_down_shape,
                            expert_gate_or_up_row_bytes,
                            expert_down_row_bytes,
                            projection_paths_of_each_expert: (0..expert_count.get())
                                .map(|expert_index| {
                                    SwigluProjectionPaths::of_module(&format!(
                                        "{EXPERTS_MODULE_PATH}.{expert_index}"
                                    ))
                                })
                                .collect(),
                            shared_expert_gate_or_up_shape: ProjectionShape::of_input(
                                hidden,
                                shared_expert_intermediate_width,
                            ),
                            shared_expert_down_shape: ProjectionShape::of_input(
                                ProjectionInputWidth::of_width(shared_expert_intermediate_width),
                                hidden.width(),
                            ),
                            shared_expert_projection_paths: SwigluProjectionPaths::of_module(
                                SHARED_EXPERT_MODULE_PATH,
                            ),
                        }
                    })
            },
        )
    }

    fn layer(
        &self,
        LayerInvariantExpertLayout {
            expert_count,
            experts_per_token,
            expert_gate_or_up_shape,
            expert_down_shape,
            expert_gate_or_up_row_bytes,
            expert_down_row_bytes,
            projection_paths_of_each_expert,
            shared_expert_gate_or_up_shape,
            shared_expert_down_shape,
            shared_expert_projection_paths:
                SwigluProjectionPaths {
                    gate: shared_gate_path,
                    up: shared_up_path,
                    down: shared_down_path,
                },
        }: &LayerInvariantExpertLayout,
        modules: &Qwen3_5LayerModules<'_>,
    ) -> Option<LayoutWithSchemaEntries<MlpLayout>> {
        let unquantized_dtype = modules.unquantized_projection_dtype;
        let hidden = u64::from(expert_gate_or_up_shape.input_width.get());
        let expert_intermediate = u64::from(expert_gate_or_up_shape.output_width.get());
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
            gate: shared_expert_projection(shared_gate_path, *shared_expert_gate_or_up_shape),
            up: shared_expert_projection(shared_up_path, *shared_expert_gate_or_up_shape),
            down: shared_expert_projection(shared_down_path, *shared_expert_down_shape),
        };
        let experts: Vec<Nvfp4SwigluExpert> = projection_paths_of_each_expert
            .iter()
            .map(
                |SwigluProjectionPaths {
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
            modules.checked_consumed_schema_entries_of_projections(&shared_expert.projections());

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
                        gate.consumed_schema_entries(
                            expert_intermediate,
                            *expert_gate_or_up_row_bytes,
                        )
                        .into_iter()
                        .chain(up.consumed_schema_entries(
                            expert_intermediate,
                            *expert_gate_or_up_row_bytes,
                        ))
                        .chain(down.consumed_schema_entries(hidden, *expert_down_row_bytes))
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
                    expert_gate_or_up_shape: *expert_gate_or_up_shape,
                    expert_down_shape: *expert_down_shape,
                    experts,
                    shared_expert,
                    shared_expert_gate_tensor_name,
                }),
                schema_entries,
            }
        })
    }
}

impl Qwen3_5Mlp for Qwen3_5MixtureOfExperts {
    fn checked_mlp_of_each_layer(
        &self,
        modules_of_each_layer: &[Qwen3_5LayerModules<'_>],
        hidden: ProjectionInputWidth,
        _adaptation_of_projection: &dyn Fn(usize, Qwen3_5LayerTensor) -> ProjectionAdaptation,
    ) -> Option<Vec<LayoutWithSchemaEntries<MlpLayout>>> {
        self.checked_layer_invariant_expert_layout(hidden).and_then(
            |layer_invariant_expert_layout| {
                modules_of_each_layer
                    .iter()
                    .map(|modules| self.layer(&layer_invariant_expert_layout, modules))
                    .collect()
            },
        )
    }
}
