use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

#[derive(Clone, Debug)]
pub struct Qwen3_5SchemaEntries {
    pub consumed: Vec<TensorSchemaEntry>,
    pub ignored: Vec<TensorSchemaEntry>,
}

impl Qwen3_5SchemaEntries {
    #[must_use]
    pub fn concatenated(parts: Vec<Self>) -> Self {
        parts.into_iter().fold(
            Self::consumed(Vec::new()),
            |Self {
                 consumed: mut concatenated_consumed,
                 ignored: mut concatenated_ignored,
             },
             Self {
                 mut consumed,
                 mut ignored,
             }| {
                concatenated_consumed.append(&mut consumed);
                concatenated_ignored.append(&mut ignored);

                Self {
                    consumed: concatenated_consumed,
                    ignored: concatenated_ignored,
                }
            },
        )
    }

    #[must_use]
    pub const fn consumed(consumed: Vec<TensorSchemaEntry>) -> Self {
        Self {
            consumed,
            ignored: Vec::new(),
        }
    }
}
