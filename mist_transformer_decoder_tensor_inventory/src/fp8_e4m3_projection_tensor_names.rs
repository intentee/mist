use crate::constants::FP8_E4M3_WEIGHT_PARAMETER_NAME;
use crate::constants::FP8_E4M3_WEIGHT_SCALE_PARAMETER_NAME;
use crate::map_tensor_names::MapTensorNames;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Fp8E4m3ProjectionTensorNames {
    pub weight: String,
    pub weight_scale: String,
}

impl Fp8E4m3ProjectionTensorNames {
    #[must_use]
    pub fn of_module(module_name: &str) -> Self {
        Self {
            weight: format!("{module_name}.{FP8_E4M3_WEIGHT_PARAMETER_NAME}"),
            weight_scale: format!("{module_name}.{FP8_E4M3_WEIGHT_SCALE_PARAMETER_NAME}"),
        }
    }
}

impl MapTensorNames for Fp8E4m3ProjectionTensorNames {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .weight
                    .with_mapped_tensor_names(map)
                    .map(|weight| Self { weight, ..value })
            })
            .and_then(|value| {
                value
                    .weight_scale
                    .with_mapped_tensor_names(map)
                    .map(|weight_scale| Self {
                        weight_scale,
                        ..value
                    })
            })
    }
}
