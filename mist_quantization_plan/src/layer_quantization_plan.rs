use crate::kv_cache_scales::KvCacheScales;
use crate::projections_reading_one_input::ProjectionsReadingOneInput;
use crate::quantized_projection::QuantizedProjection;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LayerQuantizationPlan {
    pub layer_index: usize,
    pub token_mixer_input: ProjectionsReadingOneInput,
    pub token_mixer_output_projection_input: ProjectionsReadingOneInput,
    pub gate_and_up_projection_input: ProjectionsReadingOneInput,
    pub down_projection_input: ProjectionsReadingOneInput,
    pub kv_cache_scales: KvCacheScales,
}

impl LayerQuantizationPlan {
    pub fn quantized_projections(&self) -> impl Iterator<Item = &QuantizedProjection> + Clone {
        [
            &self.token_mixer_input,
            &self.token_mixer_output_projection_input,
            &self.gate_and_up_projection_input,
            &self.down_projection_input,
        ]
        .into_iter()
        .flat_map(|ProjectionsReadingOneInput { projections, .. }| projections)
    }
}
