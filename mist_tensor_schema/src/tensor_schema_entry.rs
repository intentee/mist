use mist_dtype::dtype::Dtype;

#[derive(Clone, Debug)]
pub struct TensorSchemaEntry {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: &'static dyn Dtype,
}

impl TensorSchemaEntry {
    #[must_use]
    pub const fn new(name: String, shape: Vec<u64>, dtype: &'static dyn Dtype) -> Self {
        Self { name, shape, dtype }
    }

    #[must_use]
    pub fn checked_element_count(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(1_u64, |element_count, dimension| {
                element_count.checked_mul(*dimension)
            })
    }

    #[must_use]
    pub fn checked_storage_bytes(&self) -> Option<u64> {
        self.checked_element_count()
            .and_then(|element_count| self.dtype.checked_storage_bytes(element_count))
    }
}
