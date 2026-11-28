use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;

#[derive(Clone, Copy, Debug)]
pub enum Qwen3_5KvCacheFormat {
    Bf16,
    Fp8E4m3WithStaticScales { scale_dtype: &'static dyn Dtype },
}

impl Qwen3_5KvCacheFormat {
    #[must_use]
    pub const fn cache_dtype(self) -> &'static dyn Dtype {
        match self {
            Self::Bf16 => &Bf16Dtype,
            Self::Fp8E4m3WithStaticScales { .. } => &F8E4m3Dtype,
        }
    }
}
