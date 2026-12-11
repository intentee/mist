use crate::tensor_schema_entry::TensorSchemaEntry;

#[derive(Clone, Debug)]
pub struct TensorSchema {
    pub entries: Vec<TensorSchemaEntry>,
}
