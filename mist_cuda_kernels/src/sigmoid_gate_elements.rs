use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::binary_elementwise_arguments::BinaryElementwiseArguments;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SigmoidGateElements<TCount = NonZeroU32> {
    pub values: CudaDeviceRegion,
    pub gates: CudaDeviceRegion,
    pub element_count: TCount,
    pub output: CudaDeviceRegion,
}

impl<TCount: CountExpression> SigmoidGateElements<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> SigmoidGateElements {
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
    pub(crate) const fn binary_elementwise_arguments(&self) -> BinaryElementwiseArguments {
        let &Self {
            values,
            gates,
            element_count,
            output,
        } = self;

        BinaryElementwiseArguments {
            first_input: values,
            second_input: gates,
            element_count,
            output,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        self.binary_elementwise_arguments().validate([
            KernelBufferArgument::SigmoidGateElementsValues,
            KernelBufferArgument::SigmoidGateElementsGates,
            KernelBufferArgument::SigmoidGateElementsOutput,
        ])
    }
}

impl<TCount> WithoutBuffers for SigmoidGateElements<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            values: self.values.without_buffers(),
            gates: self.gates.without_buffers(),
            output: self.output.without_buffers(),
            ..self
        }
    }
}
