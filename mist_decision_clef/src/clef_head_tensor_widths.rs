#[derive(Clone, Copy, Debug)]
pub struct ClefHeadTensorWidths {
    pub hidden: u64,
    pub width: u64,
    pub feedforward: u64,
    pub attention_in_projection: u64,
    pub residual_features: u64,
}
