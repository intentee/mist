/// Per-token fidelity observation comparing served logits against a reference distribution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenFidelityObservation {
    pub kl_divergence: f64,
    pub top_one_agreed: bool,
    pub reference_top_one_token_id: u32,
    pub served_top_one_token_id: u32,
    pub max_absolute_logit_error: Option<f64>,
}
