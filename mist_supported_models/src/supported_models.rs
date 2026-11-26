use mist_model_variant::generation_model_variant::GenerationModelVariant;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_model_variant_decision2_eos_0_8b::decision2_eos0_8b::Decision2Eos0_8b;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;

use crate::supported_model::SupportedModel;
use crate::supported_models_error::SupportedModelsError;

#[derive(Debug)]
pub struct SupportedModels {
    models: Vec<SupportedModel>,
}

impl Default for SupportedModels {
    fn default() -> Self {
        Self {
            models: vec![
                SupportedModel::Generation(Box::new(Qwen3_5_0_8b::default())),
                SupportedModel::Decision(Box::new(Kev0_8b::default())),
                SupportedModel::Decision(Box::new(Decision2Eos0_8b::default())),
                SupportedModel::Decision(Box::new(Decision2Kai0_6b::default())),
                SupportedModel::Decision(Box::new(ClefFlash::default())),
            ],
        }
    }
}

impl SupportedModels {
    /// # Errors
    ///
    /// Returns [`SupportedModelsError::UnsupportedModel`] when no supported variant is served under this id, or [`SupportedModelsError::NotAGenerationModel`] when the variant served under it decides instead of generating.
    pub fn generation_variant(
        &self,
        served_model_id: &str,
    ) -> Result<&dyn GenerationModelVariant, SupportedModelsError> {
        self.model(served_model_id).and_then(|model| match model {
            SupportedModel::Decision(variant) => Err(SupportedModelsError::NotAGenerationModel {
                served_model_id: variant.served_model_id(),
            }),
            SupportedModel::Generation(variant) => Ok(variant.as_ref()),
        })
    }

    /// # Errors
    ///
    /// Returns [`SupportedModelsError::UnsupportedModel`] when no supported variant is served under this id.
    pub fn variant(
        &self,
        served_model_id: &str,
    ) -> Result<&dyn ModelVariant, SupportedModelsError> {
        self.model(served_model_id).map(SupportedModel::variant)
    }

    fn model(&self, served_model_id: &str) -> Result<&SupportedModel, SupportedModelsError> {
        self.models
            .iter()
            .find(|model| model.variant().served_model_id() == served_model_id)
            .ok_or_else(|| SupportedModelsError::UnsupportedModel {
                requested_served_model_id: served_model_id.to_owned(),
                supported_served_model_ids: self
                    .models
                    .iter()
                    .map(|model| model.variant().served_model_id())
                    .collect(),
            })
    }
}

#[cfg(test)]
mod tests {
    use mist_model_variant::model_variant::ModelVariant;

    use super::SupportedModels;
    use crate::supported_models_error::SupportedModelsError;

    #[test]
    fn generation_variant_is_found_by_its_served_model_id() {
        assert_eq!(
            SupportedModels::default()
                .generation_variant("qwen3.5-0.8b")
                .map(ModelVariant::served_model_id)
                .ok(),
            Some("qwen3.5-0.8b")
        );
    }

    #[test]
    fn decision_model_is_not_a_generation_model() {
        assert!(matches!(
            SupportedModels::default().generation_variant("kev-0.8b"),
            Err(SupportedModelsError::NotAGenerationModel {
                served_model_id: "kev-0.8b"
            })
        ));
    }
}
