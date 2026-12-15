use serde::Deserialize;
use serde::Serialize;

/// One structured decision criterion and its candidate options.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionQuestionInput {
    pub criterion: String,
    pub options: Vec<String>,
    #[serde(default)]
    pub option_scores: Option<Vec<f64>>,
}
