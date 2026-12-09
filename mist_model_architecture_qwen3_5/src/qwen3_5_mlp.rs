use mist_transformer_decoder_tensor_inventory::layout_with_schema_entries::LayoutWithSchemaEntries;
use mist_transformer_decoder_tensor_inventory::mlp_layout::MlpLayout;
use mist_transformer_decoder_tensor_inventory::projection_adaptation::ProjectionAdaptation;
use mist_transformer_decoder_tensor_inventory::projection_input_width::ProjectionInputWidth;

use crate::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use crate::qwen3_5_layer_modules::Qwen3_5LayerModules;
use crate::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use crate::qwen3_5_mixture_of_experts::Qwen3_5MixtureOfExperts;
use crate::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3_5Mlp {
    MixtureOfExperts(Qwen3_5MixtureOfExperts),
    Swiglu(Qwen3_5SwigluMlp),
}

impl Qwen3_5Mlp {
    pub(crate) fn mlp_of_each_layer(
        &self,
        modules_of_each_layer: &[Qwen3_5LayerModules<'_>],
        hidden: ProjectionInputWidth,
        adaptation_of_projection: &dyn Fn(usize, Qwen3_5LayerTensor) -> ProjectionAdaptation,
    ) -> Result<Vec<LayoutWithSchemaEntries<MlpLayout>>, Qwen3_5ArchitectureError> {
        match self {
            Self::MixtureOfExperts(mixture_of_experts) => {
                mixture_of_experts.mlp_of_each_layer(modules_of_each_layer, hidden)
            }
            Self::Swiglu(swiglu) => {
                swiglu.mlp_of_each_layer(modules_of_each_layer, hidden, adaptation_of_projection)
            }
        }
    }
}
