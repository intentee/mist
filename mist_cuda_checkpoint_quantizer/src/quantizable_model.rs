use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
use mist_checkpoint_provenance_declaration::quantized_model_checkpoint::QuantizedModelCheckpoint;
use mist_decision_decision2::decision2_model_variant::Decision2ModelVariant;
use mist_decision_kev::kev_model_variant::KevModelVariant;
use mist_supported_models::supported_model::SupportedModel;

use crate::cuda_checkpoint_quantizer_error::CudaCheckpointQuantizerError;

pub enum QuantizableModel<'model> {
    Decision2 {
        variant: &'model dyn Decision2ModelVariant,
        checkpoint: QuantizedModelCheckpoint<'model>,
    },
    Kev {
        variant: &'model dyn KevModelVariant,
        checkpoint: QuantizedModelCheckpoint<'model>,
    },
}

impl<'model> QuantizableModel<'model> {
    /// # Errors
    ///
    /// Returns [`CudaCheckpointQuantizerError::ModelHasNoQuantizedCheckpoint`] when the model is published as it is served rather than quantized by `mist quantize`.
    pub fn of(
        supported_model: &'model SupportedModel,
    ) -> Result<Self, CudaCheckpointQuantizerError> {
        let not_quantized = CudaCheckpointQuantizerError::ModelHasNoQuantizedCheckpoint {
            served_model_id: supported_model.variant().served_model_id(),
        };

        match supported_model {
            SupportedModel::Decision2(variant) => match variant.checkpoint() {
                ModelCheckpoint::Quantized(checkpoint) => Ok(Self::Decision2 {
                    variant: variant.as_ref(),
                    checkpoint,
                }),
                ModelCheckpoint::Published(_) => Err(not_quantized),
            },
            SupportedModel::Kev(variant) => match variant.checkpoint() {
                ModelCheckpoint::Quantized(checkpoint) => Ok(Self::Kev {
                    variant: variant.as_ref(),
                    checkpoint,
                }),
                ModelCheckpoint::Published(_) => Err(not_quantized),
            },
            SupportedModel::Clef(_)
            | SupportedModel::Generation(_)
            | SupportedModel::OpenJev(_) => Err(not_quantized),
        }
    }

    #[must_use]
    pub const fn checkpoint(&self) -> &QuantizedModelCheckpoint<'model> {
        match self {
            Self::Decision2 { checkpoint, .. } | Self::Kev { checkpoint, .. } => checkpoint,
        }
    }
}
