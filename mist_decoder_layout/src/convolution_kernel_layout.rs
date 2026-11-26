use std::num::NonZeroU32;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConvolutionKernelLayout {
    pub tensor_name: String,
    pub kernel_size: NonZeroU32,
}
