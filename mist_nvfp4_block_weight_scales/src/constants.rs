/// The machine epsilon compressed-tensors' `_get_dtype_eps` gives a zero FP8 E4M3 block scale.
pub const BLOCK_SCALE_REPLACING_ZERO: f32 = 0.125;

/// The global scale compressed-tensors' `generate_gparam` gives a tensor whose largest magnitude leaves no finite scale.
pub const GLOBAL_SCALE_REPLACING_NON_FINITE: f32 = 1.0;
