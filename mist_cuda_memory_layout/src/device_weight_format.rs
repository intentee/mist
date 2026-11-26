use mist_dtype::safetensors_dtype::SafetensorsDtype;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceWeightFormat {
    Bf16,
    F32,
    F64,
}

impl DeviceWeightFormat {
    #[must_use]
    pub const fn of_checkpoint_dtype(dtype: SafetensorsDtype) -> Self {
        match dtype {
            SafetensorsDtype::Bf16 => Self::Bf16,
            SafetensorsDtype::F32 => Self::F32,
        }
    }

    #[must_use]
    pub const fn element_byte_count(self) -> usize {
        match self {
            Self::Bf16 => size_of::<u16>(),
            Self::F32 => size_of::<f32>(),
            Self::F64 => size_of::<f64>(),
        }
    }
}
