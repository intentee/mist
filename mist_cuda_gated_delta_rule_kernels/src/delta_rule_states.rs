use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;

use crate::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;
use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use crate::recurrent_state_fragments::RecurrentStateFragments;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleStates {
    pub fragments: RecurrentStateFragments,
    pub first_open_chunk_rows_fragment: u32,
    pub first_open_chunk_keys_fragment: u32,
    pub value_head_count: NonZeroU32,
    pub query_key_head_count: NonZeroU32,
    pub key_dimension: NonZeroU32,
    pub value_dimension: NonZeroU32,
}

impl DeltaRuleStates {
    pub(crate) fn validate_chunk_fragments(
        &self,
        [open_chunk_argument, chunk_key_argument]: [GatedDeltaRuleBufferArgument; 2],
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let &Self {
            fragments,
            first_open_chunk_rows_fragment,
            first_open_chunk_keys_fragment,
            value_head_count,
            query_key_head_count,
            ..
        } = self;

        RecurrentStateFragments {
            first_fragment: first_open_chunk_rows_fragment,
            ..fragments
        }
        .validate(value_head_count.get(), open_chunk_argument)
        .and_then(|()| {
            RecurrentStateFragments {
                first_fragment: first_open_chunk_keys_fragment,
                ..fragments
            }
            .validate(query_key_head_count.get(), chunk_key_argument)
        })
    }

    pub(crate) fn validate_fragments(
        &self,
        [value_head_argument, open_chunk_argument, chunk_key_argument]: [GatedDeltaRuleBufferArgument;
            3],
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        self.fragments
            .validate(self.value_head_count.get(), value_head_argument)
            .and_then(|()| self.validate_chunk_fragments([open_chunk_argument, chunk_key_argument]))
    }
}

impl WithoutBuffers for DeltaRuleStates {
    fn without_buffers(self) -> Self {
        Self {
            fragments: self.fragments.without_buffers(),
            ..self
        }
    }
}
