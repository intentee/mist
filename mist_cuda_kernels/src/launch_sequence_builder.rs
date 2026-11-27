use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_launch::KernelLaunch;
use crate::launch_sequence::LaunchSequence;

#[derive(Clone, Debug)]
pub struct LaunchSequenceBuilder<TCount: CountExpression> {
    capacity: TCount::Counts,
    launches: Vec<KernelLaunch<TCount>>,
}

impl<TCount: CountExpression> LaunchSequenceBuilder<TCount> {
    #[must_use]
    pub const fn new(capacity: TCount::Counts) -> Self {
        Self {
            capacity,
            launches: Vec::new(),
        }
    }

    #[must_use]
    pub fn finish(self) -> LaunchSequence<TCount> {
        let Self { capacity, launches } = self;

        LaunchSequence { capacity, launches }
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a launch whose arguments are invalid at the capacity, which every round the sequence replays must fit.
    pub fn push(&mut self, launch: KernelLaunch<TCount>) -> Result<(), CudaKernelsError> {
        launch
            .resolve(self.capacity)
            .validate()
            .map(|()| self.launches.push(launch))
    }
}
