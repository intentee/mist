use mist_decoder_layout::checked_layout_dimensions::checked_layout_dimensions;
use mist_decoder_layout::mlp_layout::MlpLayout;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_decoder_layout::projection_layout::ProjectionLayout;
use mist_decoder_layout::projection_shape::ProjectionShape;
use mist_decoder_layout::swiglu_mlp_layout::SwigluMlpLayout;

use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::qwen3_5_layer_modules::Qwen3_5LayerModules;
use crate::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use crate::qwen3_5_mlp::Qwen3_5Mlp;
use crate::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen3_5SwigluMlp {
    pub intermediate_size: u64,
    pub formats: Qwen3_5MlpProjectionFormats,
}

impl Qwen3_5Mlp for Qwen3_5SwigluMlp {
    fn checked_layout(
        &self,
        modules: &Qwen3_5LayerModules<'_>,
        hidden_size: u64,
        adaptation_of_projection: &dyn Fn(Qwen3_5LayerTensor) -> ProjectionAdaptation,
    ) -> Option<MlpLayout> {
        checked_layout_dimensions([Some(hidden_size), Some(self.intermediate_size)]).map(
            |[hidden_width, intermediate_width]| {
                let expansion = ProjectionShape {
                    input_width: hidden_width,
                    output_width: intermediate_width,
                };
                let projection = |tensor: Qwen3_5LayerTensor, shape| ProjectionLayout {
                    weights: modules.projection_weights(
                        tensor.module_path_in_layer(),
                        self.formats.of_layer(modules.layer_index),
                        || adaptation_of_projection(tensor),
                    ),
                    shape,
                };

                MlpLayout::Swiglu(SwigluMlpLayout {
                    gate: projection(Qwen3_5LayerTensor::MlpGateProj, expansion),
                    up: projection(Qwen3_5LayerTensor::MlpUpProj, expansion),
                    down: projection(
                        Qwen3_5LayerTensor::MlpDownProj,
                        ProjectionShape {
                            input_width: intermediate_width,
                            output_width: hidden_width,
                        },
                    ),
                })
            },
        )
    }

    fn checked_schema_entries(
        &self,
        modules: &Qwen3_5LayerModules<'_>,
        hidden_size: u64,
    ) -> Option<Vec<TensorSchemaEntry>> {
        let intermediate_size = self.intermediate_size;
        let entries = |tensor: Qwen3_5LayerTensor, output_width, input_width| {
            modules.checked_projection_schema_entries(
                tensor.module_path_in_layer(),
                self.formats.of_layer(modules.layer_index),
                output_width,
                input_width,
            )
        };

        [
            entries(
                Qwen3_5LayerTensor::MlpGateProj,
                intermediate_size,
                hidden_size,
            ),
            entries(
                Qwen3_5LayerTensor::MlpUpProj,
                intermediate_size,
                hidden_size,
            ),
            entries(
                Qwen3_5LayerTensor::MlpDownProj,
                hidden_size,
                intermediate_size,
            ),
        ]
        .into_iter()
        .collect::<Option<Vec<Vec<TensorSchemaEntry>>>>()
        .map(|parts| parts.into_iter().flatten().collect())
    }
}
