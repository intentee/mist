#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaToolkit {
    Cuda13_2,
}

impl CudaToolkit {
    #[must_use]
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
