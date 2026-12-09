use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Nvfp4WeightGlobalScaleForm {
    Bf16Scalar,
    F32OneElement,
}

impl Nvfp4WeightGlobalScaleForm {
    #[must_use]
    pub const fn dtype(self) -> &'static dyn Dtype {
        match self {
            Self::Bf16Scalar => &Bf16Dtype,
            Self::F32OneElement => &F32Dtype,
        }
    }

    #[must_use]
    pub fn shape(self) -> Vec<u64> {
        match self {
            Self::Bf16Scalar => Vec::new(),
            Self::F32OneElement => vec![1],
        }
    }
}
