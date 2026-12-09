use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_clef_flash::clef_flash::ClefFlash;
use mist_model_variant_decision2_eos_0_8b_bf16::decision2_eos0_8b::Decision2Eos0_8b;
use mist_model_variant_decision2_eos_0_8b_nvfp4::decision2_eos0_8b_nvfp4::Decision2Eos0_8bNvfp4;
use mist_model_variant_decision2_kai_0_6b::decision2_kai0_6b::Decision2Kai0_6b;
use mist_model_variant_kev_0_8b::kev0_8b::Kev0_8b;
use mist_model_variant_kev_27b::kev27b_nvfp4::Kev27bNvfp4;
use mist_model_variant_openjev_1_1::openjev1_1_fp4::OpenJev1_1Fp4;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_model_variant_qwen3_6_35b_a3b::qwen3_6_35b_a3b::Qwen3_6_35bA3b;
use mist_model_variant_qwen3_8_27b::qwen3_8_27b::Qwen3_8_27b;

use crate::supported_model::SupportedModel;
use crate::supported_models_error::SupportedModelsError;

#[derive(Debug)]
pub struct SupportedModels {
    pub models: Vec<SupportedModel>,
}

impl Default for SupportedModels {
    fn default() -> Self {
        Self {
            models: vec![
                SupportedModel::Generation(Box::new(Qwen3_5_0_8b::default())),
                SupportedModel::Generation(Box::new(Qwen3_6_35bA3b::default())),
                SupportedModel::Generation(Box::new(Qwen3_8_27b::default())),
                SupportedModel::Kev(Box::new(Kev0_8b::default())),
                SupportedModel::Kev(Box::new(Kev27bNvfp4::default())),
                SupportedModel::Decision2(Box::new(Decision2Eos0_8b::default())),
                SupportedModel::Decision2(Box::new(Decision2Eos0_8bNvfp4::default())),
                SupportedModel::Decision2(Box::new(Decision2Kai0_6b::default())),
                SupportedModel::Clef(Box::new(ClefFlash::default())),
                SupportedModel::OpenJev(Box::new(OpenJev1_1Fp4::default())),
            ],
        }
    }
}

impl SupportedModels {
    /// # Errors
    ///
    /// Returns [`SupportedModelsError::UnsupportedModel`] when no supported model is served under this id.
    pub fn model(&self, served_model_id: &str) -> Result<&SupportedModel, SupportedModelsError> {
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

    /// # Errors
    ///
    /// Returns [`SupportedModelsError::UnsupportedModel`] when no supported model is served under this id.
    pub fn variant(
        &self,
        served_model_id: &str,
    ) -> Result<&dyn ModelVariant, SupportedModelsError> {
        self.model(served_model_id).map(SupportedModel::variant)
    }
}

#[cfg(test)]
mod tests {
    use super::SupportedModels;
    use crate::supported_model::SupportedModel;
    use crate::supported_models_error::SupportedModelsError;

    #[test]
    fn served_model_ids_resolve_to_the_family_that_serves_them() {
        let supported_models = SupportedModels::default();

        assert!(matches!(
            [
                "qwen3.5-0.8b",
                "qwen3.6-35b-a3b",
                "qwen3.8-27b",
                "kev-0.8b",
                "kev-27b-nvfp4",
                "decision-2.0-eos-0.8b",
                "decision-2.0-eos-0.8b-nvfp4",
                "decision-2.0-kai-0.6b",
                "clef-flash",
            ]
            .map(|served_model_id| supported_models.model(served_model_id)),
            [
                Ok(SupportedModel::Generation(_)),
                Ok(SupportedModel::Generation(_)),
                Ok(SupportedModel::Generation(_)),
                Ok(SupportedModel::Kev(_)),
                Ok(SupportedModel::Kev(_)),
                Ok(SupportedModel::Decision2(_)),
                Ok(SupportedModel::Decision2(_)),
                Ok(SupportedModel::Decision2(_)),
                Ok(SupportedModel::Clef(_)),
            ]
        ));
    }

    #[test]
    fn unknown_served_model_id_is_unsupported() {
        assert!(matches!(
            SupportedModels::default().model("qwen3.5-0.9b"),
            Err(SupportedModelsError::UnsupportedModel { .. })
        ));
    }
}
