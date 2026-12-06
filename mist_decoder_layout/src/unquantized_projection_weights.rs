use crate::map_tensor_names::MapTensorNames;
use crate::projection_adaptation::ProjectionAdaptation;

#[derive(Clone, Debug, PartialEq)]
pub struct UnquantizedProjectionWeights {
    pub tensor_name: String,
    pub adaptation: ProjectionAdaptation,
}

impl MapTensorNames for UnquantizedProjectionWeights {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .tensor_name
                    .with_mapped_tensor_names(map)
                    .map(|tensor_name| Self {
                        tensor_name,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .adaptation
                    .with_mapped_tensor_names(map)
                    .map(|adaptation| Self {
                        adaptation,
                        ..value
                    })
            })
    }
}
