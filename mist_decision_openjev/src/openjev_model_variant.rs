use mist_model_variant::model_variant::ModelVariant;

use crate::openjev_calibration::OpenJevCalibration;

pub trait OpenJevModelVariant: ModelVariant {
    fn calibration(&self) -> OpenJevCalibration;
}
