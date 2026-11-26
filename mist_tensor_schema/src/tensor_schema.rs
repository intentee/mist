use crate::tensor_schema_entry::TensorSchemaEntry;

#[derive(Clone, Debug)]
pub struct TensorSchema {
    pub entries: Vec<TensorSchemaEntry>,
}

impl TensorSchema {
    #[must_use]
    pub fn checked_total_storage_bytes(&self) -> Option<u64> {
        self.entries.iter().try_fold(0_u64, |total, entry| {
            entry
                .checked_storage_bytes()
                .and_then(|bytes| total.checked_add(bytes))
        })
    }
}
