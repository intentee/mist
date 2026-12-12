use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(untagged)]
pub enum OpenAiStopSequences {
    Single(String),
    Multiple(Vec<String>),
}

impl OpenAiStopSequences {
    #[must_use]
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(stop) => vec![stop],
            Self::Multiple(stops) => stops,
        }
    }
}
