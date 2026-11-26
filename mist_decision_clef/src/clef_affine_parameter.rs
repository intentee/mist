#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClefAffineParameter {
    Weight,
    Bias,
}

impl ClefAffineParameter {
    #[must_use]
    pub const fn checkpoint_suffix(self) -> &'static str {
        match self {
            Self::Weight => "weight",
            Self::Bias => "bias",
        }
    }
}
