use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_arena_layout_tests::tiny_hybrid_decoder_layout::tiny_hybrid_decoder_layout;
use mist_cuda_arena_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_arena_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_dtype::safetensors_dtype::SafetensorsDtype;

#[test]
fn fp8_e4m3_kv_cache_without_scale_tensors_is_rejected() {
    let mut decoder_layout = tiny_hybrid_decoder_layout().unwrap();

    decoder_layout.attention.kv_cache_dtype = SafetensorsDtype::F8E4m3;

    assert_eq!(
        CudaMemoryLayout::of_weights_and_workspace(
            &decoder_layout,
            tiny_step_capacity(),
            tiny_token_granularity(),
            CudaLogitReadout::Enabled,
            0
        ),
        Err(CudaMemoryLayoutError::Fp8E4m3KvCacheWithoutScaleTensors {
            key_projection_name: "model.language_model.layers.3.self_attn.k_proj.weight".to_owned(),
        })
    );
}
