use std::path::PathBuf;

use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_model_architecture::model_architecture::ModelArchitecture;

use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_weight_checkpoint::CudaWeightCheckpoint;

pub struct CudaModelWeights<'weights> {
    pub architecture: &'weights dyn ModelArchitecture,
    pub decoder_layout: DecoderLayout,
    pub checkpoints: Vec<CudaWeightCheckpoint<'weights>>,
}

impl<'weights> CudaModelWeights<'weights> {
    /// # Errors
    ///
    /// Returns [`CudaBackendError::DecoderLayoutNotDerivable`] when the architecture has no decoder layout.
    pub fn of_architecture(
        architecture: &'weights dyn ModelArchitecture,
        shard_paths: Vec<PathBuf>,
    ) -> Result<Self, CudaBackendError> {
        architecture
            .checked_decoder_layout()
            .ok_or(CudaBackendError::DecoderLayoutNotDerivable)
            .map(|decoder_layout| Self {
                architecture,
                decoder_layout,
                checkpoints: vec![CudaWeightCheckpoint {
                    tensor_schemas: architecture,
                    shard_paths,
                }],
            })
    }
}
