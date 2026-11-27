use crate::cuda_kernels_error::CudaKernelsError;
use crate::launch_schedule::LaunchSchedule;
use crate::schedule_count::ScheduleCount;
use crate::scheduled_launch::ScheduledLaunch;

#[derive(Clone, Debug)]
pub struct LaunchScheduleBuilder<TCount: ScheduleCount> {
    capacity: TCount::Counts,
    launches: Vec<ScheduledLaunch<TCount>>,
}

impl<TCount: ScheduleCount> LaunchScheduleBuilder<TCount> {
    #[must_use]
    pub const fn new(capacity: TCount::Counts) -> Self {
        Self {
            capacity,
            launches: Vec::new(),
        }
    }

    #[must_use]
    pub fn finish(self) -> LaunchSchedule<TCount> {
        let Self { capacity, launches } = self;

        LaunchSchedule { capacity, launches }
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a launch whose arguments are invalid at the capacity, which every round of the schedule must fit.
    pub fn push(&mut self, launch: ScheduledLaunch<TCount>) -> Result<(), CudaKernelsError> {
        launch
            .resolved(self.capacity)
            .validate()
            .map(|()| self.launches.push(launch))
    }
}
