/// The parameter of an NVFP4 projection that holds its packed E2M1 codes, as the `nvfp4-pack-quantized` group of `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f` names it (`model.language_model.layers.0.mlp.down_proj.weight_packed`, `U8`, in `model-00001-of-00002.safetensors`).
pub const NVFP4_PACKED_PARAMETER_NAME: &str = "weight_packed";

/// The parameter of an NVFP4 projection that holds its block scales, as `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f` names it (`model.language_model.layers.0.mlp.down_proj.weight_scale`, `F8_E4M3`, in `model-00001-of-00002.safetensors`).
pub const NVFP4_BLOCK_SCALE_PARAMETER_NAME: &str = "weight_scale";

/// The parameter of an NVFP4 projection that holds its weight global scale, as `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f` names it (`model.language_model.layers.0.mlp.down_proj.weight_global_scale` in `model-00001-of-00002.safetensors`).
pub const NVFP4_WEIGHT_GLOBAL_SCALE_PARAMETER_NAME: &str = "weight_global_scale";

/// The parameter of an NVFP4 projection that holds its input global scale, as `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f` names it (`model.language_model.layers.0.mlp.down_proj.input_global_scale` in `model-00001-of-00002.safetensors`).
pub const NVFP4_INPUT_GLOBAL_SCALE_PARAMETER_NAME: &str = "input_global_scale";

/// The parameter of an FP8 E4M3 projection that holds its weight codes, as the `float-quantized` group of `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f` names it (`model.language_model.layers.0.linear_attn.out_proj.weight`, `F8_E4M3`, in `model-00001-of-00002.safetensors`).
pub const FP8_E4M3_WEIGHT_PARAMETER_NAME: &str = "weight";

/// The parameter of an FP8 E4M3 projection that holds its per-output-channel scales, as `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f` names it (`model.language_model.layers.0.linear_attn.out_proj.weight_scale`, one BF16 scale per output row, in `model-00001-of-00002.safetensors`).
pub const FP8_E4M3_WEIGHT_SCALE_PARAMETER_NAME: &str = "weight_scale";
