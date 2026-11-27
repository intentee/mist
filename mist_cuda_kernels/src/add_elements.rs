use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::binary_elementwise_arguments::BinaryElementwiseArguments;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct AddElements<TCount = NonZeroU32> {
    pub left: CudaDeviceRegion,
    pub right: CudaDeviceRegion,
    pub element_count: TCount,
    pub output: CudaDeviceRegion,
}

impl<TCount: CountExpression> AddElements<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> AddElements {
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
    pub(crate) const fn binary_elementwise_arguments(&self) -> BinaryElementwiseArguments {
        let &Self {
            left,
            right,
            element_count,
            output,
        } = self;

        BinaryElementwiseArguments {
            first_input: left,
            second_input: right,
            element_count,
            output,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        self.binary_elementwise_arguments().validate([
            KernelBufferArgument::AddElementsLeft,
            KernelBufferArgument::AddElementsRight,
            KernelBufferArgument::AddElementsOutput,
        ])
    }
}
