use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::element_pair::ElementPair;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::schedule_count::ScheduleCount;

#[derive(Clone, Copy, Debug)]
pub struct SwigluElements<TCount = NonZeroU32> {
    pub gate: CudaDeviceRegion,
    pub up: CudaDeviceRegion,
    pub element_count: TCount,
    pub output: CudaDeviceRegion,
}

impl<TCount: ScheduleCount> SwigluElements<TCount> {
    #[must_use]
    pub fn resolved(self, counts: TCount::Counts) -> SwigluElements {
        let Self {
            gate,
            up,
            element_count,
            output,
        } = self;

        SwigluElements {
            gate,
            up,
            element_count: element_count.resolve(counts),
            output,
        }
    }
}

impl SwigluElements {
    pub(crate) const fn element_pair(&self) -> ElementPair {
        let &Self {
            gate,
            up,
            element_count,
            output,
        } = self;

        ElementPair {
            first: gate,
            second: up,
            element_count,
            output,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        self.element_pair().validate([
            KernelBufferArgument::SwigluElementsGate,
            KernelBufferArgument::SwigluElementsUp,
            KernelBufferArgument::SwigluElementsOutput,
        ])
    }
}
