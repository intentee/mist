use mist_decision_clef::clef_model_variant::ClefModelVariant;
use mist_decision_decision2::decision2_model_variant::Decision2ModelVariant;
use mist_model_variant::generation_model_variant::GenerationModelVariant;
use mist_model_variant::model_variant::ModelVariant;

#[derive(Debug)]
pub enum SupportedModel {
    Clef(Box<dyn ClefModelVariant>),
    Decision(Box<dyn ModelVariant>),
    Decision2(Box<dyn Decision2ModelVariant>),
    Generation(Box<dyn GenerationModelVariant>),
}

impl SupportedModel {
    #[must_use]
    pub fn variant(&self) -> &dyn ModelVariant {
        match self {
            Self::Clef(variant) => variant.as_ref(),
            Self::Decision(variant) => variant.as_ref(),
            Self::Decision2(variant) => variant.as_ref(),
            Self::Generation(variant) => variant.as_ref(),
        }
    }
}
