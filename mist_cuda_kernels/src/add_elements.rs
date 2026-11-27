use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::element_pair::ElementPair;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::schedule_count::ScheduleCount;

#[derive(Clone, Copy, Debug)]
pub struct AddElements<TCount = NonZeroU32> {
    pub left: CudaDeviceRegion,
    pub right: CudaDeviceRegion,
    pub element_count: TCount,
    pub output: CudaDeviceRegion,
}

impl<TCount: ScheduleCount> AddElements<TCount> {
    #[must_use]
    pub fn resolved(self, counts: TCount::Counts) -> AddElements {
        let Self {
            left,
            right,
            element_count,
            output,
        } = self;

        AddElements {
            left,
            right,
            element_count: element_count.resolve(counts),
            output,
        }
    }
}

impl AddElements {
    pub(crate) const fn element_pair(&self) -> ElementPair {
        let &Self {
            left,
            right,
            element_count,
            output,
        } = self;

        ElementPair {
            first: left,
            second: right,
            element_count,
            output,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        self.element_pair().validate([
            KernelBufferArgument::AddElementsLeft,
            KernelBufferArgument::AddElementsRight,
            KernelBufferArgument::AddElementsOutput,
        ])
    }
}
