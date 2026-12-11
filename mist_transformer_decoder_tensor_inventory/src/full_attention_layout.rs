use crate::kv_cache_scale_tensors::KvCacheScaleTensors;
use crate::projection_layout::ProjectionLayout;
use crate::rms_norm_layout::RmsNormLayout;
use crate::token_mixer_layout::TokenMixerLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct FullAttentionLayout {
    pub query_projection: ProjectionLayout,
    pub key_projection: ProjectionLayout,
    pub value_projection: ProjectionLayout,
    pub output_projection: ProjectionLayout,
    pub query_norm: RmsNormLayout,
    pub key_norm: RmsNormLayout,
    pub kv_cache_scale_tensors: KvCacheScaleTensors,
}

impl TokenMixerLayout for FullAttentionLayout {
    fn projections(&self) -> Vec<&ProjectionLayout> {
        vec![
            &self.query_projection,
            &self.key_projection,
            &self.value_projection,
            &self.output_projection,
        ]
    }
}
