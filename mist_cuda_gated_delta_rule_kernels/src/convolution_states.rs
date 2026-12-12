use std::num::NonZeroU32;

use crate::recurrent_state_fragments::RecurrentStateFragments;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConvolutionStates {
    pub fragments: RecurrentStateFragments,
    pub channel_count: NonZeroU32,
    pub kernel_size: NonZeroU32,
}
