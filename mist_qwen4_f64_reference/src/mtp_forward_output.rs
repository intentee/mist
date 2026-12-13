/// Output hidden hyper-states and vocabulary logits produced by one `f64` reference MTP pass.
pub struct MtpForwardOutput {
    pub hidden_states: Vec<Vec<f64>>,
    pub logits: Vec<Vec<f64>>,
}
