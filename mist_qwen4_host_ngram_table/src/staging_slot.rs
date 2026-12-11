#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StagingSlot {
    First,
    Second,
}

impl StagingSlot {
    pub const fn toggled(self) -> Self {
        match self {
            Self::First => Self::Second,
            Self::Second => Self::First,
        }
    }
}
