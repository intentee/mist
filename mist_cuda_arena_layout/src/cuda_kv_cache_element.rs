#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaKvCacheElement {
    Bf16,
    Fp8E4m3,
}

impl CudaKvCacheElement {
    #[must_use]
    pub const fn element_byte_count(self) -> usize {
        match self {
            Self::Bf16 => size_of::<u16>(),
            Self::Fp8E4m3 => size_of::<u8>(),
        }
    }
}
