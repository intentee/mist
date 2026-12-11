#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SafetensorsDtype {
    Bf16,
    F32,
    F8E4m3,
    I64,
    U8,
}

impl SafetensorsDtype {
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::F8E4m3 => "F8_E4M3",
            Self::I64 => "I64",
            Self::U8 => "U8",
        }
    }
}
