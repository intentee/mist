use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceWeightFormat {
    Bf16,
    F32,
    F64,
    StoredBytes,
}

impl DeviceWeightFormat {
    #[must_use]
    pub const fn of_checkpoint_dtype(dtype: DenseFloatDtype) -> Self {
        match dtype {
            DenseFloatDtype::Bf16 => Self::Bf16,
            DenseFloatDtype::F32 => Self::F32,
        }
    }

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
