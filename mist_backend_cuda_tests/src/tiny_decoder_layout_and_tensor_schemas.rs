use mist_model_architecture::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_model_architecture::model_architecture::ModelArchitecture;

use crate::cuda_backend_tests_error::CudaBackendTestsError;

/// # Errors
///
/// Returns [`CudaBackendTestsError::LayoutAndSchemasNotDerivable`] when the architecture has no decoder layout and tensor schemas.
pub fn tiny_decoder_layout_and_tensor_schemas(
    architecture: &dyn ModelArchitecture,
) -> Result<DecoderLayoutAndTensorSchemas, CudaBackendTestsError> {
    architecture
        .checked_decoder_layout_and_tensor_schemas()
        .ok_or(CudaBackendTestsError::LayoutAndSchemasNotDerivable)
}
