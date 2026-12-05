#[derive(Clone, Copy, Debug)]
pub struct ClefHeadTensorWidths {
    pub backbone_hidden: u64,
    pub head_width: u64,
    pub feedforward: u64,
    pub attention_in_projection: u64,
    pub residual_features: u64,
}
