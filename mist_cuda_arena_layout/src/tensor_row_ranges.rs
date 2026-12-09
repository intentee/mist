use mist_transformer_decoder_tensor_inventory::map_tensor_names::MapTensorNames;

use crate::row_range::RowRange;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorRowRanges {
    pub tensor_name: String,
    pub row_ranges: Vec<RowRange>,
}

impl MapTensorNames for TensorRowRanges {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        self.tensor_name
            .with_mapped_tensor_names(map)
            .map(|tensor_name| Self {
                tensor_name,
                ..self
            })
    }
}
