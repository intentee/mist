use crate::kv_cache_scale_tensors::KvCacheScaleTensors;
use crate::map_tensor_names::MapTensorNames;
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

impl MapTensorNames for FullAttentionLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .query_projection
                    .with_mapped_tensor_names(map)
                    .map(|query_projection| Self {
                        query_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .key_projection
                    .with_mapped_tensor_names(map)
                    .map(|key_projection| Self {
                        key_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .value_projection
                    .with_mapped_tensor_names(map)
                    .map(|value_projection| Self {
                        value_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .output_projection
                    .with_mapped_tensor_names(map)
                    .map(|output_projection| Self {
                        output_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .query_norm
                    .with_mapped_tensor_names(map)
                    .map(|query_norm| Self {
                        query_norm,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .key_norm
                    .with_mapped_tensor_names(map)
                    .map(|key_norm| Self { key_norm, ..value })
            })
            .and_then(|value| {
                value
                    .kv_cache_scale_tensors
                    .with_mapped_tensor_names(map)
                    .map(|kv_cache_scale_tensors| Self {
                        kv_cache_scale_tensors,
                        ..value
                    })
            })
    }
}
