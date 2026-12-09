/// The header every kernel is compiled with, which asserts the toolkit and clang that the macros this crate defines name.
pub const PINNED_TOOLCHAIN_HEADER_PATH: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/headers/pinned_toolchain.cuh");
/// The device headers every kernel package shares, on the include path of every kernel, which is compiled with the device limits of the launcher and the FP8 E4M3 and NVFP4 format constants the quantization headers read.
pub const SHARED_DEVICE_HEADERS_DIRECTORY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/headers");
/// The headers of the CUTLASS v4.8.1 submodule (`vendor/cutlass`), which kernels running `CuTe` MMA atoms include as system headers.
pub const VENDORED_CUTLASS_INCLUDE_DIRECTORY: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../vendor/cutlass/include");
