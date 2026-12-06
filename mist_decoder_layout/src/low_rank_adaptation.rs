use std::num::NonZeroU32;

use crate::map_tensor_names::MapTensorNames;

#[derive(Clone, Debug, PartialEq)]
pub struct LowRankAdaptation {
    pub down_tensor_name: String,
    pub up_tensor_name: String,
    pub rank: NonZeroU32,
    pub scale: f64,
}

impl MapTensorNames for LowRankAdaptation {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .down_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|down_tensor_name| Self {
                        down_tensor_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .up_tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|up_tensor_name| Self {
                        up_tensor_name,
                        ..value
                    })
            })
    }
}
