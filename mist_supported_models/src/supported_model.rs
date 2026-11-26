use mist_model_variant::generation_model_variant::GenerationModelVariant;
use mist_model_variant::model_variant::ModelVariant;

#[derive(Debug)]
pub enum SupportedModel {
    Decision(Box<dyn ModelVariant>),
    Generation(Box<dyn GenerationModelVariant>),
}

impl SupportedModel {
    #[must_use]
    pub fn variant(&self) -> &dyn ModelVariant {
        match self {
            Self::Decision(variant) => variant.as_ref(),
            Self::Generation(variant) => variant.as_ref(),
        }
    }
}
