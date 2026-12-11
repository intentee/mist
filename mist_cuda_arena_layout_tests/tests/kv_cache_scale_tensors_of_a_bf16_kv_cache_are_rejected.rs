use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_arena_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_arena_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_decoder_layout_fixtures::tiny_fp8_decoder::tiny_fp8_decoder;
use mist_dtype::safetensors_dtype::SafetensorsDtype;

#[test]
fn kv_cache_scale_tensors_of_a_bf16_kv_cache_are_rejected() {
    let mut decoder_layout = tiny_fp8_decoder()
        .decoder_layout_and_tensor_schemas()
        .unwrap()
        .decoder_layout;

    decoder_layout.attention.kv_cache_dtype = SafetensorsDtype::Bf16;

    assert_eq!(
        CudaMemoryLayout::of_weights_and_workspace(
            &decoder_layout,
            tiny_step_capacity(),
            tiny_token_granularity(),
            CudaLogitReadout::Enabled,
            0
        ),
        Err(CudaMemoryLayoutError::KvCacheScaleTensorsForBf16KvCache {
            key_scale_tensor_name: "model.language_model.layers.3.self_attn.k_scale".to_owned(),
        })
    );
}
