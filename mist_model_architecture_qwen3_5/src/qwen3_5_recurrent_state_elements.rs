#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen3_5RecurrentStateElements {
    pub convolution_state: u64,
    pub delta_rule_state: u64,
}
