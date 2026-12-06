use std::num::NonZeroU32;

use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;

use crate::map_tensor_names::MapTensorNames;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EmbeddingLayout {
    pub tensor_name: String,
    pub row_count: NonZeroU32,
    pub width: NonZeroU32,
    pub dtype: DenseFloatDtype,
}

impl MapTensorNames for EmbeddingLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self).and_then(|value| {
            value
                .tensor_name
                .with_mapped_tensor_names(map)
                .map(|tensor_name| Self {
                    tensor_name,
                    ..value
                })
        })
    }
}
