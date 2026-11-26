use std::path::PathBuf;

use mist_cuda_model_server::cuda_generation_server::CudaGenerationServer;
use mist_cuda_model_server::cuda_model_server_error::CudaModelServerError;
use mist_cuda_model_server::engine_checkpoint_files::EngineCheckpointFiles;
use mist_cuda_model_server_tests::cached_qwen3_5_0_8b_engine_files::cached_qwen3_5_0_8b_engine_files;
use mist_cuda_serving_device::cuda_serving_device::CudaServingDevice;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_supported_devices::supported_devices::SupportedDevices;

#[tokio::test]
async fn cuda_generation_server_refuses_a_tokenizer_it_cannot_open() {
    let supported_devices = SupportedDevices::default();
    let CudaServingDevice {
        kernels,
        device_profile,
    } = CudaServingDevice::open(&supported_devices).unwrap();

    assert!(matches!(
        CudaGenerationServer {
            variant: &Qwen3_5_0_8b::default(),
            device_profile,
            checkpoint_files: EngineCheckpointFiles {
                tokenizer_path: PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
                    .join("absent_tokenizer.json"),
                ..cached_qwen3_5_0_8b_engine_files().unwrap()
            },
        }
        .start(kernels)
        .await,
        Err(CudaModelServerError::TokenizerNotOpenable(_))
    ));
}
