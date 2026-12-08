use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

pub struct WrittenTensor {
    pub schema_entry: TensorSchemaEntry,
    pub bytes: Vec<u8>,
}
