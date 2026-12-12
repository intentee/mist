/// Parameter holding packed E2M1 NVFP4 weight codes (`U8`).
pub const NVFP4_PACKED_PARAMETER_NAME: &str = "weight_packed";

/// Parameter holding per-block NVFP4 scales (`F8_E4M3`).
pub const NVFP4_BLOCK_SCALE_PARAMETER_NAME: &str = "weight_scale";

/// Parameter holding per-tensor NVFP4 weight global scale (`F32`).
pub const NVFP4_WEIGHT_GLOBAL_SCALE_PARAMETER_NAME: &str = "weight_global_scale";

/// Parameter holding per-tensor NVFP4 input global scale (`F32`).
pub const NVFP4_INPUT_GLOBAL_SCALE_PARAMETER_NAME: &str = "input_global_scale";

/// Parameter holding FP8 E4M3 weight codes (`F8_E4M3`).
pub const FP8_E4M3_WEIGHT_PARAMETER_NAME: &str = "weight";

/// Parameter holding per-output-channel FP8 E4M3 scales.
pub const FP8_E4M3_WEIGHT_SCALE_PARAMETER_NAME: &str = "weight_scale";
