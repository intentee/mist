use crate::finish_reason::FinishReason;
use crate::generated_token::GeneratedToken;

#[derive(Clone, Debug, PartialEq)]
pub enum GenerationEnding {
    MaxGeneratedTokenCountReached,
    StopTokenGenerated { stop_token: GeneratedToken },
}

impl GenerationEnding {
    #[must_use]
    pub const fn finish_reason(&self) -> FinishReason {
        match self {
            Self::MaxGeneratedTokenCountReached => FinishReason::MaxGeneratedTokenCountReached,
            Self::StopTokenGenerated { .. } => FinishReason::StopTokenGenerated,
        }
    }
}
