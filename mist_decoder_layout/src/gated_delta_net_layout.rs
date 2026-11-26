use crate::convolution_kernel_layout::ConvolutionKernelLayout;
use crate::delta_rule_heads_layout::DeltaRuleHeadsLayout;
use crate::projection_layout::ProjectionLayout;
use crate::rms_norm_layout::RmsNormLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct GatedDeltaNetLayout {
    pub query_key_value_projection: ProjectionLayout,
    pub output_gate_projection: ProjectionLayout,
    pub beta_projection: ProjectionLayout,
    pub decay_projection: ProjectionLayout,
    pub convolution_kernel: ConvolutionKernelLayout,
    pub a_log_tensor_name: String,
    pub dt_bias_tensor_name: String,
    pub output_norm: RmsNormLayout,
    pub output_projection: ProjectionLayout,
    pub heads: DeltaRuleHeadsLayout,
    pub l2_norm_epsilon: f64,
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
