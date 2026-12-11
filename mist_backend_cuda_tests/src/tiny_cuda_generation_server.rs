use std::path::PathBuf;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_cuda_generation_http_server::cuda_generation_server::CudaGenerationServer;
use mist_cuda_opened_device_with_kernels::cuda_serving_device::CudaServingDevice;
use mist_http_node_lifecycle::mist_server::MistServer;
use mist_supported_devices::supported_devices::SupportedDevices;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;

use crate::constants::TINY_MAX_CONTEXT_TOKENS;
use crate::cuda_backend_tests_error::CudaBackendTestsError;

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] when the CUDA serving device cannot be opened or the server fails to start.
pub async fn start_tiny_cuda_generation_server(
    served_model_id: &'static str,
    decoder_layout_and_tensor_schemas: DecoderLayoutAndTensorSchemas,
    weight_shard_paths: Vec<PathBuf>,
    tokenizer: OpenedTokenizer,
) -> Result<MistServer<CudaBackend, LlguidanceTokenConstraint>, CudaBackendTestsError> {
    let supported_devices = SupportedDevices::default();
    let CudaServingDevice {
        kernels,
        device_profile,
    } = CudaServingDevice::open(&supported_devices)
        .map_err(CudaBackendTestsError::ServingDeviceNotOpened)?;

    CudaGenerationServer {
        served_model_id,
        max_context_tokens: TINY_MAX_CONTEXT_TOKENS,
        eos_token_text: "<|endoftext|>",
        further_end_of_generation_token_texts: &["<|im_end|>"],
        warmup_token_text: "<|im_start|>",
        decoder_layout_and_tensor_schemas,
        device_profile,
        weight_shard_paths,
        tokenizer,
    }
    .start(kernels)
    .await
    .map_err(CudaBackendTestsError::GenerationServerNotStarted)
}
