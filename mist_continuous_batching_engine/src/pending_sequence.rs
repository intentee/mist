use mist_admission_controller::prompt_token_ids::PromptTokenIds;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;

use crate::decision_id::DecisionId;
use crate::generation_id::GenerationId;
use crate::generation_request::GenerationRequest;
use crate::planned_decision_fork::PlannedDecisionFork;

pub enum PendingSequence<TTokenConstraint> {
    Decision {
        decision_id: DecisionId,
        request: DecisionRowsRequest,
        planned_fork: PlannedDecisionFork,
    },
    Generation {
        generation_id: GenerationId,
        request: GenerationRequest<TTokenConstraint>,
    },
}

impl<TTokenConstraint> PromptTokenIds for PendingSequence<TTokenConstraint> {
    fn prompt_token_ids(&self) -> &[u32] {
        match self {
            Self::Decision {
                request:
                    DecisionRowsRequest {
                        shared_prefix_token_ids,
                        ..
                    },
                ..
            } => shared_prefix_token_ids,
            Self::Generation {
                request:
                    GenerationRequest {
                        prompt_token_ids, ..
                    },
                ..
            } => prompt_token_ids,
        }
    }
}
