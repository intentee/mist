#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SafetensorsDtype {
    Bf16,
    F32,
    F8E4m3,
    U8,
}

impl SafetensorsDtype {
    #[must_use]
    pub const fn element_byte_count(self) -> usize {
        match self {
            Self::Bf16 => size_of::<u16>(),
            Self::F32 => size_of::<f32>(),
            Self::F8E4m3 | Self::U8 => size_of::<u8>(),
        }
    }

    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::F8E4m3 => "F8_E4M3",
            Self::U8 => "U8",
        }
    }
}
