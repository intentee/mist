use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::cuda_backend_error::CudaBackendError;

pub struct CudaModelWeights {
    pub decoder_layout: DecoderLayout,
    pub checkpoints: Vec<ValidatedSafetensorsCheckpoint>,
}

impl CudaModelWeights {
    /// # Errors
    ///
    /// Returns [`CudaBackendError::DecoderLayoutNotDerivable`] when the architecture has no decoder layout.
    pub fn of_architecture(
        architecture: &dyn ModelArchitecture,
        checkpoint: ValidatedSafetensorsCheckpoint,
    ) -> Result<Self, CudaBackendError> {
        architecture
            .checked_decoder_layout()
            .ok_or(CudaBackendError::DecoderLayoutNotDerivable)
            .map(|decoder_layout| Self {
                decoder_layout,
                checkpoints: vec![checkpoint],
            })
    }
}
