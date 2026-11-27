#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClangVersion {
    Clang22_1_8,
}

impl ClangVersion {
    #[must_use]
    pub const fn major_version(self) -> u32 {
        match self {
            Self::Clang22_1_8 => 22,
        }
    }

    #[must_use]
    pub const fn minor_version(self) -> u32 {
        match self {
            Self::Clang22_1_8 => 1,
        }
    }

    #[must_use]
    pub const fn patch_version(self) -> u32 {
        match self {
            Self::Clang22_1_8 => 8,
        }
    }
}
