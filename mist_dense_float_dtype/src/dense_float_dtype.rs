use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseFloatDtype {
    Bf16,
    F32,
}

impl DenseFloatDtype {
    #[must_use]
    pub const fn dtype(self) -> &'static dyn Dtype {
        match self {
            Self::Bf16 => &Bf16Dtype,
            Self::F32 => &F32Dtype,
        }
    }
}
