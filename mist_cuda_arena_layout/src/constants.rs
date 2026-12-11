use mist_dtype::safetensors_dtype::SafetensorsDtype;

/// The alignment of the regions laid out in the arena: the 256 bytes CUDA aligns every allocation of its driver and runtime APIs to (CUDA C++ Programming Guide 12.9, section 6.3.2, "Device Memory Accesses"), so each region is aligned as an allocation of its own would be, and a layout from any allocated base matches the layout from base 0, so the layout a profile computes at base 0 is byte-identical to the one loaded into the arena.
pub const FIXED_REGION_ALIGNMENT: usize = 256;
/// The element type the kernels keep convolution and delta-rule state in: F32.
pub const KERNEL_RECURRENT_STATE_DTYPE: SafetensorsDtype = SafetensorsDtype::F32;
