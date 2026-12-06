use std::fmt::Debug;

use mist_decoder_layout::layout_with_schema_entries::LayoutWithSchemaEntries;
use mist_decoder_layout::mlp_layout::MlpLayout;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;
use mist_decoder_layout::projection_input_width::ProjectionInputWidth;

use crate::qwen3_5_layer_modules::Qwen3_5LayerModules;
use crate::qwen3_5_layer_tensor::Qwen3_5LayerTensor;

pub trait Qwen3_5Mlp: Debug + Sync {
    fn checked_mlp_of_each_layer(
        &self,
        modules_of_each_layer: &[Qwen3_5LayerModules<'_>],
        hidden: ProjectionInputWidth,
        adaptation_of_projection: &dyn Fn(usize, Qwen3_5LayerTensor) -> ProjectionAdaptation,
    ) -> Option<Vec<LayoutWithSchemaEntries<MlpLayout>>>;
}
