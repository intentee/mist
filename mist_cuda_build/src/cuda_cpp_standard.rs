#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaCppStandard {
    Cpp17,
}

impl CudaCppStandard {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cpp17 => "c++17",
        }
    }
}
