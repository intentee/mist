use std::num::NonZeroU32;

use crate::schedule_counts::ScheduleCounts;

pub trait ScheduleCount: Copy {
    type Counts: ScheduleCounts;

    fn resolve(self, counts: Self::Counts) -> NonZeroU32;
}
