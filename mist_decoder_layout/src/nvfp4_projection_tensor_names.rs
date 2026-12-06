use crate::constants::NVFP4_BLOCK_SCALE_PARAMETER_NAME;
use crate::constants::NVFP4_INPUT_GLOBAL_SCALE_PARAMETER_NAME;
use crate::constants::NVFP4_PACKED_PARAMETER_NAME;
use crate::constants::NVFP4_WEIGHT_GLOBAL_SCALE_PARAMETER_NAME;
use crate::map_tensor_names::MapTensorNames;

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

impl MapTensorNames for Nvfp4ProjectionTensorNames {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self)
            .and_then(|value| {
                value
                    .packed
                    .with_mapped_tensor_names(map)
                    .map(|packed| Self { packed, ..value })
            })
            .and_then(|value| {
                value
                    .block_scale
                    .with_mapped_tensor_names(map)
                    .map(|block_scale| Self {
                        block_scale,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .weight_global_scale
                    .with_mapped_tensor_names(map)
                    .map(|weight_global_scale| Self {
                        weight_global_scale,
                        ..value
                    })
            })
            .and_then(|value| {
                value
                    .input_global_scale
                    .with_mapped_tensor_names(map)
                    .map(|input_global_scale| Self {
                        input_global_scale,
                        ..value
                    })
            })
    }
}
