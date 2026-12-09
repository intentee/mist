use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;

use crate::recurrent_state_fragments::RecurrentStateFragments;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConvolutionStates {
    pub fragments: RecurrentStateFragments,
    pub channel_count: NonZeroU32,
    pub kernel_size: NonZeroU32,
}

impl WithoutBuffers for ConvolutionStates {
    fn without_buffers(self) -> Self {
        Self {
            fragments: self.fragments.without_buffers(),
            ..self
        }
    }
}
