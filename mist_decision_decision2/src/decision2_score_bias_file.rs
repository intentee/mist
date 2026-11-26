use serde::Deserialize;
use serde::de::IgnoredAny;

use crate::decision2_score_bias_entries::Decision2ScoreBiasEntries;
use crate::decision2_score_bias_format::Decision2ScoreBiasFormat;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Decision2ScoreBiasFile {
    pub fit: IgnoredAny,
    pub format: Decision2ScoreBiasFormat,
    pub model_sha256: IgnoredAny,
    pub offsets: Decision2ScoreBiasEntries,
}
