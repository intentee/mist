#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaGpuArchitecture {
    Sm120a,
}

impl CudaGpuArchitecture {
    #[must_use]
    pub const fn nvcc_name(self) -> &'static str {
        match self {
            Self::Sm120a => "sm_120a",
        }
    }
}
