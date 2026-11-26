use serde::Deserialize;

#[derive(Deserialize)]
pub enum Decision2ScoreBiasFormat {
    #[serde(rename = "dev2-score-bias-v1")]
    Dev2ScoreBiasV1,
}
