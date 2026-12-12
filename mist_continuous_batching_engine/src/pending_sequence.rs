use mist_admission_controller::prompt_token_ids::PromptTokenIds;

use crate::generation_id::GenerationId;
use crate::generation_request::GenerationRequest;
use crate::preempted_generation::PreemptedGeneration;

pub enum PendingSequence<TTokenConstraint> {
    Fresh {
        generation_id: GenerationId,
        request: GenerationRequest<TTokenConstraint>,
    },
    Preempted(PreemptedGeneration<TTokenConstraint>),
}

impl<TTokenConstraint> PendingSequence<TTokenConstraint> {
    pub const fn generation_id(&self) -> GenerationId {
        match self {
            Self::Fresh { generation_id, .. }
            | Self::Preempted(PreemptedGeneration { generation_id, .. }) => *generation_id,
        }
    }
}

impl<TTokenConstraint> PromptTokenIds for PendingSequence<TTokenConstraint> {
    fn prompt_token_ids(&self) -> &[u32] {
        match self {
            Self::Fresh {
                request:
                    GenerationRequest {
                        prompt_token_ids, ..
                    },
                ..
            } => prompt_token_ids,
            Self::Preempted(PreemptedGeneration {
                known_token_ids, ..
            }) => known_token_ids,
        }
    }
}
