use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::binary_elementwise_arguments::BinaryElementwiseArguments;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct SwigluElements<TCount = NonZeroU32> {
    pub gate: CudaDeviceRegion,
    pub up: CudaDeviceRegion,
    pub element_count: TCount,
    pub output: CudaDeviceRegion,
}

impl<TCount: CountExpression> SwigluElements<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Values) -> SwigluElements {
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
    pub(crate) const fn binary_elementwise_arguments(&self) -> BinaryElementwiseArguments {
        let &Self {
            gate,
            up,
            element_count,
            output,
        } = self;

        BinaryElementwiseArguments {
            first_input: gate,
            second_input: up,
            element_count,
            output,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        self.binary_elementwise_arguments().validate([
            KernelBufferArgument::SwigluElementsGate,
            KernelBufferArgument::SwigluElementsUp,
            KernelBufferArgument::SwigluElementsOutput,
        ])
    }
}
