use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use mist_cuda_generation_server::cuda_generation_server::CudaGenerationServer;
use mist_cuda_generation_server_tests::cached_qwen3_5_0_8b_generation_files::cached_qwen3_5_0_8b_generation_files;
use mist_cuda_serving_device::cuda_serving_device::CudaServingDevice;
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_supported_devices::supported_devices::SupportedDevices;

#[tokio::test]
async fn cuda_generation_server_answers_a_chat_completion_until_its_shutdown() {
    let variant = Qwen3_5_0_8b::default();
    let supported_devices = SupportedDevices::default();
    let CudaServingDevice {
        kernels,
        device_profile,
    } = CudaServingDevice::open(&supported_devices).unwrap();
    let mist_server = CudaGenerationServer {
        variant: &variant,
        device_profile,
        checkpoint_files: cached_qwen3_5_0_8b_generation_files().unwrap(),
    }
    .start(kernels)
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (shutdown_sender, shutdown_receiver) = oneshot::channel::<()>();
    let serving = tokio::spawn(mist_server.serve(listener, async move {
        drop(shutdown_receiver.await);
    }));
    let completion = SocketJsonResponse::post(
        address,
        "/v1/chat/completions",
        &json!({
            "model": variant.served_model_id(),
            "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
            "thinking": "disabled",
            "temperature": 0.0,
            "max_completion_tokens": 16
        }),
    )
    .await
    .unwrap();

    shutdown_sender.send(()).unwrap();

    assert_eq!(
        [
            completion.field("/choices/0/message/content"),
            completion.field("/choices/0/finish_reason"),
            Some(json!(serving.await.unwrap().is_ok())),
        ],
        [
            Some(json!(" Paris")),
            Some(json!("stop")),
            Some(json!(true))
        ]
    );
}
