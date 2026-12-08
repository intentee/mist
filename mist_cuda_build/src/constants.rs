/// The header every kernel is compiled with, which asserts the toolkit and clang that the macros this crate defines name.
pub const PINNED_TOOLCHAIN_HEADER_PATH: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/headers/pinned_toolchain.cuh");
