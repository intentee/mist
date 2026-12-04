use crate::constants::FP8_E4M3_WEIGHT_PARAMETER_NAME;
use crate::constants::FP8_E4M3_WEIGHT_SCALE_PARAMETER_NAME;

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
