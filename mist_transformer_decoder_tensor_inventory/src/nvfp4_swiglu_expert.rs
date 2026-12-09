use crate::map_tensor_names::MapTensorNames;
use crate::nvfp4_projection_weights::Nvfp4ProjectionWeights;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Nvfp4SwigluExpert {
    pub gate: Nvfp4ProjectionWeights,
    pub up: Nvfp4ProjectionWeights,
    pub down: Nvfp4ProjectionWeights,
}

impl MapTensorNames for Nvfp4SwigluExpert {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .gate
                    .with_mapped_tensor_names(map)
                    .map(|gate| Self { gate, ..value })
            })
            .and_then(|value| {
                value
                    .up
                    .with_mapped_tensor_names(map)
                    .map(|up| Self { up, ..value })
            })
            .and_then(|value| {
                value
                    .down
                    .with_mapped_tensor_names(map)
                    .map(|down| Self { down, ..value })
            })
    }
}
