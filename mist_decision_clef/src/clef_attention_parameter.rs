#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClefAttentionParameter {
    InProjectionWeight,
    InProjectionBias,
    OutProjectionWeight,
    OutProjectionBias,
}

impl ClefAttentionParameter {
    #[must_use]
    pub const fn checkpoint_suffix(self) -> &'static str {
        match self {
            Self::InProjectionWeight => "in_proj_weight",
            Self::InProjectionBias => "in_proj_bias",
            Self::OutProjectionWeight => "out_proj.weight",
            Self::OutProjectionBias => "out_proj.bias",
        }
    }
}
