use std::fmt;

use serde::Deserialize;
use serde::Deserializer;
use serde::de::MapAccess;
use serde::de::Visitor;

use crate::decision2_score_bias_entry::Decision2ScoreBiasEntry;

struct Decision2ScoreBiasEntriesVisitor;

impl<'de> Visitor<'de> for Decision2ScoreBiasEntriesVisitor {
    type Value = Decision2ScoreBiasEntries;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("an object from score level counts to their logit offsets")
    }

    fn visit_map<TMapAccess: MapAccess<'de>>(
        self,
        mut map: TMapAccess,
    ) -> Result<Self::Value, TMapAccess::Error> {
        let mut entries = Vec::new();

        while let Some((level_count_key, offsets)) = map.next_entry()? {
            entries.push(Decision2ScoreBiasEntry {
                level_count_key,
                offsets,
            });
        }

        Ok(Decision2ScoreBiasEntries { entries })
    }
}

pub struct Decision2ScoreBiasEntries {
    pub entries: Vec<Decision2ScoreBiasEntry>,
}

impl<'de> Deserialize<'de> for Decision2ScoreBiasEntries {
    fn deserialize<TDeserializer: Deserializer<'de>>(
        deserializer: TDeserializer,
    ) -> Result<Self, TDeserializer::Error> {
        deserializer.deserialize_map(Decision2ScoreBiasEntriesVisitor)
    }
}
