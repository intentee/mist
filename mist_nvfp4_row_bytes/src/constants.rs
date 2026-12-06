use std::num::NonZeroU32;

/// The E2M1 codes one byte of a packed NVFP4 weight holds: two 4-bit codes, as `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f` packs the 5,120 input columns of `model.language_model.layers.0.mlp.gate_proj` into 2,560 bytes per row of its `weight_packed` (`U8`, `[17408, 2560]`).
pub const NVFP4_ELEMENTS_PER_PACKED_BYTE: NonZeroU32 = NonZeroU32::MIN.saturating_add(1);

/// The elements one NVFP4 block scale covers: the 16-element blocks of the models spec, the `group_size` 16 of the `nvfp4-pack-quantized` group in `config.json` of `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f`.
pub const NVFP4_ELEMENTS_PER_BLOCK: NonZeroU32 = NonZeroU32::MIN.saturating_add(15);

/// The bytes one block's packed codes take: the 16 elements of `NVFP4_ELEMENTS_PER_BLOCK` at the 2 per byte of `NVFP4_ELEMENTS_PER_PACKED_BYTE`.
pub const NVFP4_PACKED_BYTES_PER_BLOCK: NonZeroU32 = NonZeroU32::MIN.saturating_add(7);
