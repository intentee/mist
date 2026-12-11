use crate::constants::NVFP4_BLOCK_SCALE_PARAMETER_NAME;
use crate::constants::NVFP4_INPUT_GLOBAL_SCALE_PARAMETER_NAME;
use crate::constants::NVFP4_PACKED_PARAMETER_NAME;
use crate::constants::NVFP4_WEIGHT_GLOBAL_SCALE_PARAMETER_NAME;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Nvfp4ProjectionTensorNames {
    pub packed: String,
    pub block_scale: String,
    pub weight_global_scale: String,
    pub input_global_scale: String,
}

impl Nvfp4ProjectionTensorNames {
    #[must_use]
    pub fn of_module(module_name: &str) -> Self {
        Self {
            packed: format!("{module_name}.{NVFP4_PACKED_PARAMETER_NAME}"),
            block_scale: format!("{module_name}.{NVFP4_BLOCK_SCALE_PARAMETER_NAME}"),
            weight_global_scale: format!(
                "{module_name}.{NVFP4_WEIGHT_GLOBAL_SCALE_PARAMETER_NAME}"
            ),
            input_global_scale: format!("{module_name}.{NVFP4_INPUT_GLOBAL_SCALE_PARAMETER_NAME}"),
        }
    }
}
