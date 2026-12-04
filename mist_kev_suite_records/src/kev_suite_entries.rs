use std::fmt;
use std::marker::PhantomData;

use serde::Deserialize;
use serde::Deserializer;
use serde::de::MapAccess;
use serde::de::Visitor;

use crate::kev_suite_entry::KevSuiteEntry;

struct KevSuiteEntriesVisitor<TValue> {
    value: PhantomData<TValue>,
}

impl<'de, TValue: Deserialize<'de>> Visitor<'de> for KevSuiteEntriesVisitor<TValue> {
    type Value = KevSuiteEntries<TValue>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a JSON object whose entries keep their order")
    }

    fn visit_map<TMapAccess: MapAccess<'de>>(
        self,
        mut map: TMapAccess,
    ) -> Result<Self::Value, TMapAccess::Error> {
        let mut entries = Vec::new();

        while let Some((key, value)) = map.next_entry()? {
            entries.push(KevSuiteEntry { key, value });
        }

        Ok(KevSuiteEntries { entries })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KevSuiteEntries<TValue> {
    pub entries: Vec<KevSuiteEntry<TValue>>,
}

impl<'de, TValue: Deserialize<'de>> Deserialize<'de> for KevSuiteEntries<TValue> {
    fn deserialize<TDeserializer: Deserializer<'de>>(
        deserializer: TDeserializer,
    ) -> Result<Self, TDeserializer::Error> {
        deserializer.deserialize_map(KevSuiteEntriesVisitor { value: PhantomData })
    }
}
