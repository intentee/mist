use std::iter;

use mist_decoder_layout::checked_layout_dimensions::checked_layout_dimensions;
use mist_decoder_layout::mixture_of_experts_layout::MixtureOfExpertsLayout;
use mist_decoder_layout::mlp_layout::MlpLayout;
use mist_decoder_layout::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_decoder_layout::nvfp4_swiglu_expert::Nvfp4SwigluExpert;
use mist_decoder_layout::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_decoder_layout::projection_format::ProjectionFormat;
use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_decoder_layout::projection_shape::ProjectionShape;
use mist_decoder_layout::swiglu_mlp_layout::SwigluMlpLayout;
use mist_model_architecture_qwen3_5::qwen3_5_layer_modules::Qwen3_5LayerModules;
use mist_model_architecture_qwen3_5::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_schema_entries::Qwen3_5SchemaEntries;

use crate::constants::DOWN_PROJECTION_NAME;
use crate::constants::EXPERTS_MODULE_PATH;
use crate::constants::GATE_PROJECTION_NAME;
use crate::constants::ROUTER_MODULE_PATH;
use crate::constants::SHARED_EXPERT_GATE_MODULE_PATH;
use crate::constants::SHARED_EXPERT_MODULE_PATH;
use crate::constants::UP_PROJECTION_NAME;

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
    fn expert_module_path(expert_index: u64) -> String {
        format!("{EXPERTS_MODULE_PATH}.{expert_index}")
    }

    fn swiglu_projection_paths(module_path: &str) -> [String; 3] {
        [
            GATE_PROJECTION_NAME,
            UP_PROJECTION_NAME,
            DOWN_PROJECTION_NAME,
        ]
        .map(|projection_name| format!("{module_path}.{projection_name}"))
    }

    fn swiglu_schema_entries(
        modules: &Qwen3_5LayerModules<'_>,
        module_path: &str,
        format: ProjectionFormat,
        hidden_size: u64,
        intermediate_size: u64,
    ) -> Option<Qwen3_5SchemaEntries> {
        let [gate, up, down] = Self::swiglu_projection_paths(module_path);

        [
            modules.checked_expert_projection_schema_entries(
                &gate,
                format,
                intermediate_size,
                hidden_size,
            ),
            modules.checked_expert_projection_schema_entries(
                &up,
                format,
                intermediate_size,
                hidden_size,
            ),
            modules.checked_expert_projection_schema_entries(
                &down,
                format,
                hidden_size,
                intermediate_size,
            ),
        ]
        .into_iter()
        .collect::<Option<Vec<Qwen3_5SchemaEntries>>>()
        .map(Qwen3_5SchemaEntries::concatenated)
    }
}

impl Qwen3_5Mlp for Qwen3_5MixtureOfExperts {
    fn checked_layout(
        &self,
        modules: &Qwen3_5LayerModules<'_>,
        hidden_size: u64,
        _adaptation_of_projection: &dyn Fn(Qwen3_5LayerTensor) -> ProjectionAdaptation,
    ) -> Option<MlpLayout> {
        checked_layout_dimensions([
            Some(hidden_size),
            Some(self.expert_count),
            Some(self.experts_per_token),
            Some(self.expert_intermediate_size),
            Some(self.shared_expert_intermediate_size),
        ])
        .filter(|[_, expert_count, experts_per_token, ..]| experts_per_token <= expert_count)
        .map(
            |[
                hidden_width,
                _,
                experts_per_token,
                expert_intermediate_width,
                shared_expert_intermediate_width,
            ]| {
                let [shared_gate, shared_up, shared_down] =
                    Self::swiglu_projection_paths(SHARED_EXPERT_MODULE_PATH).map(|path| {
                        modules.projection_weights(&path, self.shared_expert_format, || {
                            ProjectionAdaptation::Unadapted
                        })
                    });
                let shared_expansion = ProjectionShape {
                    input_width: hidden_width,
                    output_width: shared_expert_intermediate_width,
                };

                MlpLayout::MixtureOfExperts(MixtureOfExpertsLayout {
                    router_tensor_name: modules.unquantized_tensor_name(ROUTER_MODULE_PATH),
                    experts_per_token,
                    expert_gate_or_up_shape: ProjectionShape {
                        input_width: hidden_width,
                        output_width: expert_intermediate_width,
                    },
                    experts: (0..self.expert_count)
                        .map(|expert_index| {
                            let [gate, up, down] = Self::swiglu_projection_paths(
                                &Self::expert_module_path(expert_index),
                            )
                            .map(|path| Nvfp4ProjectionWeights {
                                module_name: modules.module_name(&path),
                                weight_global_scale_form: self
                                    .expert_nvfp4_weight_global_scale_form,
                            });

                            Nvfp4SwigluExpert { gate, up, down }
                        })
                        .collect(),
                    shared_expert: SwigluMlpLayout {
                        gate: ProjectionLayout {
                            weights: shared_gate,
                            shape: shared_expansion,
                        },
                        up: ProjectionLayout {
                            weights: shared_up,
                            shape: shared_expansion,
                        },
                        down: ProjectionLayout {
                            weights: shared_down,
                            shape: ProjectionShape {
                                input_width: shared_expert_intermediate_width,
                                output_width: hidden_width,
                            },
                        },
                    },
                    shared_expert_gate_tensor_name: modules
                        .unquantized_tensor_name(SHARED_EXPERT_GATE_MODULE_PATH),
                })
            },
        )
    }

    fn checked_schema_entries(
        &self,
        modules: &Qwen3_5LayerModules<'_>,
        hidden_size: u64,
    ) -> Option<Qwen3_5SchemaEntries> {
        let unquantized_entries = |module_path: &str, output_width: u64| {
            modules.checked_projection_schema_entries(
                module_path,
                ProjectionFormat::Unquantized,
                output_width,
                hidden_size,
            )
        };

        iter::once(unquantized_entries(ROUTER_MODULE_PATH, self.expert_count))
            .chain((0..self.expert_count).map(|expert_index| {
                Self::swiglu_schema_entries(
                    modules,
                    &Self::expert_module_path(expert_index),
                    ProjectionFormat::Nvfp4(self.expert_nvfp4_weight_global_scale_form),
                    hidden_size,
                    self.expert_intermediate_size,
                )
            }))
            .chain([
                Self::swiglu_schema_entries(
                    modules,
                    SHARED_EXPERT_MODULE_PATH,
                    self.shared_expert_format,
                    hidden_size,
                    self.shared_expert_intermediate_size,
                ),
                unquantized_entries(SHARED_EXPERT_GATE_MODULE_PATH, 1),
            ])
            .collect::<Option<Vec<Qwen3_5SchemaEntries>>>()
            .map(Qwen3_5SchemaEntries::concatenated)
    }
}
