use std::num::NonZeroU32;

use mist_cuda_activation_quantization_kernels::activation_quantization_launch::ActivationQuantizationLaunch;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_launch::EmbeddingLookupLaunch;

use crate::unsplit_kernel_launch::UnsplitKernelLaunch;

#[derive(Clone, Debug, PartialEq)]
pub enum KernelLaunch<TCount = NonZeroU32> {
    ActivationQuantization(ActivationQuantizationLaunch<TCount>),
    EmbeddingLookup(EmbeddingLookupLaunch<TCount>),
    Unsplit(Box<UnsplitKernelLaunch<TCount>>),
}
