use crate::rms_norm_weight_form::RmsNormWeightForm;

#[derive(Clone, Debug, PartialEq)]
pub struct RmsNormLayout {
    pub weight_tensor_name: String,
    pub weight_form: RmsNormWeightForm,
    pub epsilon: f64,
}
