use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;

use crate::cuda_backend_tests_error::CudaBackendTestsError;

/// # Errors
///
/// Returns [`CudaBackendTestsError::LayoutAndSchemasNotDerivable`] when the architecture has no decoder layout and tensor schemas.
pub fn tiny_decoder_layout_and_tensor_schemas(
    architecture: &dyn ModelArchitecture,
) -> Result<DecoderLayoutAndTensorSchemas, CudaBackendTestsError> {
    architecture
        .decoder_layout_and_tensor_schemas()
        .map_err(CudaBackendTestsError::LayoutAndSchemasNotDerivable)
}
