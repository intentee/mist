use crate::counts::Counts;
use crate::dependent_launch::DependentLaunch;

pub trait RoundCounts {
    type Counts: Counts;

    fn of_counts(counts: Self::Counts) -> Self;

    fn counts(&self) -> Self::Counts;

    fn dependent_launch(&self) -> DependentLaunch;
}
