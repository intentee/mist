use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;

pub const FIXED_REGION_ALIGNMENT: usize = 256;
pub const KERNEL_KV_CACHE_DTYPE: DenseFloatDtype = DenseFloatDtype::Bf16;
pub const KERNEL_RECURRENT_STATE_DTYPE: DenseFloatDtype = DenseFloatDtype::F32;
