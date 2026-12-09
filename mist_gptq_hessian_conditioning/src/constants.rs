use std::num::NonZeroU16;

/// The damping GPTQ adds to the Hessian diagonal, as a fraction of its mean: 1 %, from Frantar et al. (ICLR 2023) and the `dampening_frac: 0.01` of the Qwen3.8-27B-NVFP4 recipe of `RedHatAI`.
pub const DAMPING_FRACTION_OF_MEAN_DIAGONAL: f32 = 0.01;

/// Columns of one Cholesky block: its 64 x 64 f32 diagonal block (16 KiB) fits the 48 KiB of static shared memory a CUDA thread block holds, where the panel solve stages it.
pub const CHOLESKY_BLOCK_COLUMNS: NonZeroU16 = NonZeroU16::MIN.saturating_add(63);

/// Columns GPTQ quantizes before folding their quantization errors into the columns after them: the lazy batch size of Frantar et al. (ICLR 2023) and the `block_size: 128` of the Qwen3.8-27B-NVFP4 recipe of `RedHatAI`.
pub const GPTQ_BLOCK_COLUMNS: NonZeroU16 = NonZeroU16::MIN.saturating_add(127);
