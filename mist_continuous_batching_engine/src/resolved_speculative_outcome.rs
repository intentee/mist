use mist_speculative_verification::speculative_verification_error::SpeculativeVerificationError;
use mist_speculative_verification::speculative_verification_outcome::SpeculativeVerificationOutcome;

pub enum ResolvedSpeculativeOutcome {
    Verified(SpeculativeVerificationOutcome),
    Failed(SpeculativeVerificationError),
}
