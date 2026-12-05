use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;

/// The alignment of the regions laid out in the arena: the 256 bytes CUDA aligns every allocation of its driver and runtime APIs to (CUDA C++ Programming Guide 12.9, section 6.3.2, "Device Memory Accesses"), so each region is aligned as an allocation of its own would be, and a layout from any allocated base matches the layout from base 0 (TODO.md, "CUDA allocations are 256-byte aligned").
pub const FIXED_REGION_ALIGNMENT: usize = 256;
/// The element type the kernels keep convolution and delta-rule state in: F32, the `mamba_ssm_dtype` that `config.json` declares in `Qwen/Qwen3.5-0.8B@2fc06364`, `RedHatAI/Qwen3.8-27B-NVFP4@5dd2bd1f` and `RedHatAI/Qwen3.6-35B-A3B-NVFP4@e94a930c`, and which the convolution state shares (TODO.md, "the checkpoint declares only the latter, and mist keeps both in F32").
pub const KERNEL_RECURRENT_STATE_DTYPE: DenseFloatDtype = DenseFloatDtype::F32;
