#[derive(Clone, Copy, Debug)]
pub struct ClefHeadTensorWidths {
    pub backbone_hidden: u64,
    pub joint_head_hidden: u64,
    pub feedforward: u64,
    pub attention_in_projection_output: u64,
    pub residual_scorer_input: u64,
}
