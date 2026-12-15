use mist_admission_controller::admission_request::AdmissionRequest;
use mist_admission_controller::admission_workload_class::AdmissionWorkloadClass;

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

impl<TTokenConstraint> AdmissionRequest for PendingSequence<TTokenConstraint> {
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

    fn workload_class(&self) -> AdmissionWorkloadClass {
        let is_decision = match self {
            Self::Fresh {
                request:
                    GenerationRequest {
                        log_probability_request,
                        ..
                    },
                ..
            }
            | Self::Preempted(PreemptedGeneration {
                log_probability_request,
                ..
            }) => log_probability_request.is_selected_logits(),
        };
        if is_decision {
            AdmissionWorkloadClass::Decision
        } else {
            AdmissionWorkloadClass::Completion
        }
    }
}
