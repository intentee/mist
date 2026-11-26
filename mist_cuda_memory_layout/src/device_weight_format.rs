#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceWeightFormat {
    Bf16,
    F64,
}

impl DeviceWeightFormat {
    #[must_use]
    pub const fn element_byte_count(self) -> usize {
        match self {
            Self::Bf16 => size_of::<u16>(),
            Self::F64 => size_of::<f64>(),
        }
    }
}
