use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::schedule_count::ScheduleCount;
use crate::schedule_counts::ScheduleCounts;
use crate::scheduled_launch::ScheduledLaunch;

#[derive(Clone, Debug)]
pub struct LaunchSchedule<TCount: ScheduleCount> {
    pub(crate) capacity: TCount::Counts,
    pub(crate) launches: Vec<ScheduledLaunch<TCount>>,
}

impl<TCount: ScheduleCount> LaunchSchedule<TCount> {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of counts above the capacity the schedule was validated for, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn run(
        &self,
        kernels: &CudaKernels,
        counts: TCount::Counts,
    ) -> Result<(), CudaKernelsError> {
        counts.ensure_within(self.capacity).and_then(|()| {
            self.launches
                .iter()
                .try_for_each(|launch| launch.resolved(counts).launch(kernels))
        })
    }
}
