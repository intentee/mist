use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::binary_elementwise_arguments::BinaryElementwiseArguments;
use crate::paged_attention_buffer_argument::PagedAttentionBufferArgument;
use crate::paged_attention_kernels_error::PagedAttentionKernelsError;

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

    pub(crate) fn validate(&self) -> Result<(), PagedAttentionKernelsError> {
        self.binary_elementwise_arguments().validate([
            PagedAttentionBufferArgument::SigmoidGateElementsValues,
            PagedAttentionBufferArgument::SigmoidGateElementsGates,
            PagedAttentionBufferArgument::SigmoidGateElementsOutput,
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
