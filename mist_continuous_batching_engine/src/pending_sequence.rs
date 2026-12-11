use mist_admission_controller::prompt_token_ids::PromptTokenIds;

use crate::generation_id::GenerationId;
use crate::generation_request::GenerationRequest;

pub struct PendingSequence<TTokenConstraint> {
    pub generation_id: GenerationId,
    pub request: GenerationRequest<TTokenConstraint>,
}

impl<TTokenConstraint> PromptTokenIds for PendingSequence<TTokenConstraint> {
    fn prompt_token_ids(&self) -> &[u32] {
        &self.request.prompt_token_ids
    }
}
