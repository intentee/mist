use crate::counts::Counts;

pub trait RoundCounts {
    type Counts: Counts;

    fn of_counts(counts: Self::Counts) -> Self;

    fn counts(&self) -> Self::Counts;
}
