use std::num::NonZeroU32;

use crate::recurrent_state_fragments::RecurrentStateFragments;
use crate::without_buffers::WithoutBuffers;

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
