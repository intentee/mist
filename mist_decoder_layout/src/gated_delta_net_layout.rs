use crate::map_tensor_names::MapTensorNames;
use crate::projection_layout::ProjectionLayout;
use crate::rms_norm_layout::RmsNormLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct GatedDeltaNetLayout {
    pub query_key_value_projection: ProjectionLayout,
    pub output_gate_projection: ProjectionLayout,
    pub beta_projection: ProjectionLayout,
    pub decay_projection: ProjectionLayout,
    pub convolution_kernel_tensor_name: String,
    pub a_log_tensor_name: String,
    pub dt_bias_tensor_name: String,
    pub output_norm: RmsNormLayout,
    pub output_projection: ProjectionLayout,
}

impl GatedDeltaNetLayout {
    #[must_use]
    pub fn projections(&self) -> Vec<&ProjectionLayout> {
        vec![
            &self.query_key_value_projection,
            &self.output_gate_projection,
            &self.beta_projection,
            &self.decay_projection,
            &self.output_projection,
        ]
    }
}

impl MapTensorNames for GatedDeltaNetLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .query_key_value_projection
                    .with_mapped_tensor_names(map)
                    .map(|query_key_value_projection| Self {
                        query_key_value_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .output_gate_projection
                    .with_mapped_tensor_names(map)
                    .map(|output_gate_projection| Self {
                        output_gate_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .beta_projection
                    .with_mapped_tensor_names(map)
                    .map(|beta_projection| Self {
                        beta_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .decay_projection
                    .with_mapped_tensor_names(map)
                    .map(|decay_projection| Self {
                        decay_projection,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .convolution_kernel_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|convolution_kernel_tensor_name| Self {
                        convolution_kernel_tensor_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .a_log_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|a_log_tensor_name| Self {
                        a_log_tensor_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .dt_bias_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|dt_bias_tensor_name| Self {
                        dt_bias_tensor_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .output_norm
                    .with_mapped_tensor_names(map)
                    .map(|output_norm| Self {
                        output_norm,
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
    }
}
