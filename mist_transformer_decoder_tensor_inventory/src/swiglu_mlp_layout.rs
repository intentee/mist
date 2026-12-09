use crate::map_tensor_names::MapTensorNames;
use crate::projection_layout::ProjectionLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct SwigluMlpLayout {
    pub gate: ProjectionLayout,
    pub up: ProjectionLayout,
    pub down: ProjectionLayout,
}

impl SwigluMlpLayout {
    #[must_use]
    pub fn projections(&self) -> Vec<&ProjectionLayout> {
        vec![&self.gate, &self.up, &self.down]
    }
}

impl MapTensorNames for SwigluMlpLayout {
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
