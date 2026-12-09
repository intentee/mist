use crate::map_tensor_names::MapTensorNames;
use crate::rms_norm_weight_form::RmsNormWeightForm;

#[derive(Clone, Debug, PartialEq)]
pub struct RmsNormLayout {
    pub weight_tensor_name: String,
    pub weight_form: RmsNormWeightForm,
    pub epsilon: f64,
}

impl MapTensorNames for RmsNormLayout {
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self).and_then(|value| {
            value
                .weight_tensor_name
                .with_mapped_tensor_names(map)
                .map(|weight_tensor_name| Self {
                    weight_tensor_name,
                    ..value
                })
        })
    }
}
