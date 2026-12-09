use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension::DecoderLayoutDimension;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension_value::DecoderLayoutDimensionValue;
use mist_transformer_decoder_tensor_inventory::layout_with_schema_entries::LayoutWithSchemaEntries;
use mist_transformer_decoder_tensor_inventory::mlp_layout::MlpLayout;
use mist_transformer_decoder_tensor_inventory::projection_adaptation::ProjectionAdaptation;
use mist_transformer_decoder_tensor_inventory::projection_input_width::ProjectionInputWidth;
use mist_transformer_decoder_tensor_inventory::projection_layout::ProjectionLayout;
use mist_transformer_decoder_tensor_inventory::projection_shape::ProjectionShape;
use mist_transformer_decoder_tensor_inventory::swiglu_mlp_layout::SwigluMlpLayout;

use crate::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use crate::qwen3_5_layer_modules::Qwen3_5LayerModules;
use crate::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use crate::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen3_5SwigluMlp {
    pub intermediate_size: u64,
    pub formats: Qwen3_5MlpProjectionFormats,
}

impl Qwen3_5SwigluMlp {
    pub(crate) fn mlp_of_each_layer(
        &self,
        modules_of_each_layer: &[Qwen3_5LayerModules<'_>],
        hidden: ProjectionInputWidth,
        adaptation_of_projection: &dyn Fn(usize, Qwen3_5LayerTensor) -> ProjectionAdaptation,
    ) -> Result<Vec<LayoutWithSchemaEntries<MlpLayout>>, Qwen3_5ArchitectureError> {
        DecoderLayoutDimensionValue {
            dimension: DecoderLayoutDimension::IntermediateWidth,
            value: self.intermediate_size,
        }
        .non_zero_u32()
        .map_err(Qwen3_5ArchitectureError::DecoderLayoutInvalid)
        .and_then(|intermediate_width| {
            let expansion = ProjectionShape {
                input_width: hidden,
                output_width: intermediate_width,
            };
            let contraction = ProjectionShape {
                input_width: ProjectionInputWidth::of_columns(intermediate_width),
                output_width: hidden.columns(),
            };

            modules_of_each_layer
                .iter()
                .map(|modules| {
                    let format = self.formats.of_layer(modules.layer_index);
                    let projection = |tensor: Qwen3_5LayerTensor, shape| ProjectionLayout {
                        weights: modules.projection_weights(
                            tensor.module_path_in_layer(),
                            format,
                            || adaptation_of_projection(modules.layer_index, tensor),
                        ),
                        shape,
                    };
                    let layout = SwigluMlpLayout {
                        gate: projection(Qwen3_5LayerTensor::MlpGateProj, expansion),
                        up: projection(Qwen3_5LayerTensor::MlpUpProj, expansion),
                        down: projection(Qwen3_5LayerTensor::MlpDownProj, contraction),
                    };
                    let schema_entries =
                        modules.consumed_schema_entries_of_projections(&layout.projections());

                    schema_entries.map(|schema_entries| LayoutWithSchemaEntries {
                        layout: MlpLayout::Swiglu(layout),
                        schema_entries,
                    })
                })
                .collect()
        })
    }
}
