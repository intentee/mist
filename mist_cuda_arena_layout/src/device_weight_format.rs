#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceWeightFormat {
    Bf16,
    F32,
    F64,
    StoredBytes,
}

impl DeviceWeightFormat {
    #[must_use]
    pub const fn element_byte_count(self) -> usize {
        match self {
            Self::Bf16 => size_of::<u16>(),
            Self::F32 => size_of::<f32>(),
            Self::F64 => size_of::<f64>(),
            Self::StoredBytes => size_of::<u8>(),
        }
    }
}
