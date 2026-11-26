#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SafetensorsDtype {
    Bf16,
    F32,
}

impl SafetensorsDtype {
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
        }
    }
}
