use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::cuda_backend_tests_error::CudaBackendTestsError;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend_of_decoder;
use mist_backend_cuda_tests::tiny_cuda_full_attention_decoder::tiny_cuda_full_attention_decoder;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_weight_upload_encoder::weight_upload_encoder_error::WeightUploadEncoderError;

#[test]
fn weight_not_exact_in_bf16_is_rejected_at_load() {
    let mut decoder_layout_and_tensor_schemas = tiny_cuda_full_attention_decoder()
        .decoder_layout_and_tensor_schemas()
        .unwrap();

    for entry in &mut decoder_layout_and_tensor_schemas
        .tensor_schemas
        .consumed
        .entries
    {
        if entry.name == "model.language_model.layers.0.self_attn.q_proj.weight" {
            entry.dtype = &F32Dtype;
        }
    }

    assert!(matches!(
        tiny_cuda_backend_of_decoder(
            &decoder_layout_and_tensor_schemas,
            CudaLogitReadout::Enabled,
        ),
        Err(CudaBackendTestsError::BackendNotLoaded(
            CudaBackendError::WeightNotEncoded(
                WeightUploadEncoderError::WeightNotExactInBf16 { tensor_name }
            )
        )) if tensor_name == "model.language_model.layers.0.self_attn.q_proj.weight"
    ));
}
