/// The machine epsilon of bfloat16, 2^-7, which compressed-tensors' `_get_dtype_eps` gives a zero BF16 scale.
pub const ZERO_SCALE_REPLACEMENT: f32 = 0.007_812_5;
