use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_arena_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_arena_layout_tests::tiny_hybrid_decoder_layout::tiny_hybrid_decoder_layout;
use mist_cuda_arena_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_arena_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_transformer_decoder_tensor_inventory::lm_head_layout::LmHeadLayout;

#[test]
fn logit_readout_of_a_model_without_an_lm_head_is_rejected() {
    let mut decoder_layout = tiny_hybrid_decoder_layout().unwrap();

    decoder_layout.lm_head = LmHeadLayout::NotInModel;

    assert!(matches!(
        CudaMemoryLayout::new(
            &decoder_layout,
            tiny_step_capacity(),
            tiny_token_granularity(),
            CudaLogitReadout::Enabled,
            tiny_cache_capacity(),
            0,
        ),
        Err(CudaMemoryLayoutError::LogitReadoutWithoutLmHead)
    ));
}
