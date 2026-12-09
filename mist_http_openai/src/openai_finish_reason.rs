use serde::Serialize;

use mist_continuous_batching_engine::finish_reason::FinishReason;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiFinishReason {
    Length,
    Stop,
    ToolCalls,
}

impl From<FinishReason> for OpenAiFinishReason {
    fn from(finish_reason: FinishReason) -> Self {
        match finish_reason {
            FinishReason::MaxGeneratedTokenCountReached => Self::Length,
            FinishReason::StopTokenGenerated => Self::Stop,
        }
    }
}
