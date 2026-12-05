#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaToolkit {
    Cuda13_2,
}

impl CudaToolkit {
    #[must_use]
    /// `CUDART_VERSION` as `cuda_runtime_api.h` encodes it, 1000 × major + 10 × minor (13020 for CUDA 13.2).
    pub const fn cudart_version(self) -> i32 {
        self.major_version()
            .saturating_mul(1000)
            .saturating_add(self.minor_version().saturating_mul(10))
    }

    #[must_use]
    pub const fn major_version(self) -> i32 {
        match self {
            Self::Cuda13_2 => 13,
        }
    }

    #[must_use]
    pub const fn minor_version(self) -> i32 {
        match self {
            Self::Cuda13_2 => 2,
        }
    }
}
