use std::num::NonZeroU32;

use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use mist_backend_cuda_tests::tiny_cuda_generation_server::start_tiny_cuda_generation_server;
use mist_backend_cuda_tests::tiny_cuda_hybrid_decoder::tiny_cuda_hybrid_decoder;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_decoder_layout_fixtures::synthetic_decoder_spec::SyntheticDecoderSpec;
use mist_http_test_client::socket_json_response::SocketJsonResponse;
use mist_safetensors_checkpoint_tests::written_shard::WrittenShard;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;

#[tokio::test]
async fn tiny_cuda_generation_server_serves_health_and_completions() {
    let spec = SyntheticDecoderSpec {
        embedding_rows: NonZeroU32::MIN.saturating_add(271),
        ..tiny_cuda_hybrid_decoder()
    };
    let decoder_layout_and_tensor_schemas = spec.decoder_layout_and_tensor_schemas().unwrap();
    let shard = WrittenShard::write(
        &SyntheticSafetensorsShard { seed: 1 }
            .generate_contents(&decoder_layout_and_tensor_schemas.tensor_schemas)
            .unwrap(),
    )
    .unwrap();
    let mist_server = Box::pin(start_tiny_cuda_generation_server(
        "tiny-qwen4-test",
        decoder_layout_and_tensor_schemas,
        vec![shard.path],
        OpenedTokenizer::open(&tiny_byte_level_tokenizer_path()).unwrap(),
    ))
    .await
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (shutdown_sender, shutdown_receiver) = oneshot::channel::<()>();
    let serving = tokio::spawn(mist_server.serve(listener, || Ok(()), async move {
        drop(shutdown_receiver.await);
    }));
    let health = SocketJsonResponse::get(address, "/v1/health")
        .await
        .unwrap();
    let completion = SocketJsonResponse::post(
        address,
        "/v1/chat/completions",
        &json!({
            "model": "tiny-qwen4-test",
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 16,
            "temperature": 0.0,
            "thinking": "disabled",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "word",
                    "schema": {"const": "abc"},
                    "strict": true
                }
            }
        }),
    )
    .await
    .unwrap();

    shutdown_sender.send(()).unwrap();
    let backend = serving.await.unwrap().unwrap();
    backend.close().unwrap();

    assert_eq!(health.field("/readiness"), Some(json!("ready")));
    assert_eq!(
        completion.field("/choices/0/message/content"),
        Some(json!("\"abc\""))
    );
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
