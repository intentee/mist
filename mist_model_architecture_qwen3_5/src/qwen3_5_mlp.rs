use std::fmt::Debug;

use mist_decoder_layout::mlp_layout::MlpLayout;
use mist_decoder_layout::projection_adaptation::ProjectionAdaptation;

use crate::qwen3_5_layer_modules::Qwen3_5LayerModules;
use crate::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use crate::qwen3_5_schema_entries::Qwen3_5SchemaEntries;

pub trait Qwen3_5Mlp: Debug + Sync {
    fn checked_layout(
        &self,
        modules: &Qwen3_5LayerModules<'_>,
        hidden_size: u64,
        adaptation_of_projection: &dyn Fn(Qwen3_5LayerTensor) -> ProjectionAdaptation,
    ) -> Option<MlpLayout>;

    fn checked_schema_entries(
        &self,
        modules: &Qwen3_5LayerModules<'_>,
        hidden_size: u64,
    ) -> Option<Qwen3_5SchemaEntries>;
}
