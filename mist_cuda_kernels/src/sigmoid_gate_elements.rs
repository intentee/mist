use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::element_pair::ElementPair;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::schedule_count::ScheduleCount;

#[derive(Clone, Copy, Debug)]
pub struct SigmoidGateElements<TCount = NonZeroU32> {
    pub values: CudaDeviceRegion,
    pub gates: CudaDeviceRegion,
    pub element_count: TCount,
    pub output: CudaDeviceRegion,
}

impl<TCount: ScheduleCount> SigmoidGateElements<TCount> {
    #[must_use]
    pub fn resolved(self, counts: TCount::Counts) -> SigmoidGateElements {
        let Self {
            values,
            gates,
            element_count,
            output,
        } = self;

        SigmoidGateElements {
            values,
            gates,
            element_count: element_count.resolve(counts),
            output,
        }
    }
}

impl SigmoidGateElements {
    pub(crate) const fn element_pair(&self) -> ElementPair {
        let &Self {
            values,
            gates,
            element_count,
            output,
        } = self;

        ElementPair {
            first: values,
            second: gates,
            element_count,
            output,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        self.element_pair().validate([
            KernelBufferArgument::SigmoidGateElementsValues,
            KernelBufferArgument::SigmoidGateElementsGates,
            KernelBufferArgument::SigmoidGateElementsOutput,
        ])
    }
}
