use serde::Serialize;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAiTokenLogProbability {
    pub token: String,
    pub logprob: f64,
    pub bytes: Vec<u8>,
}
