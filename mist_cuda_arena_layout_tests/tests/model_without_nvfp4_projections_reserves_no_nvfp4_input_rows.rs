use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_arena_layout_tests::tiny_hybrid_decoder_layout::tiny_hybrid_decoder_layout;
use mist_cuda_arena_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_arena_layout_tests::tiny_token_granularity::tiny_token_granularity;

#[test]
fn model_without_nvfp4_projections_reserves_no_nvfp4_input_rows() {
    let layout = CudaMemoryLayout::new(
        &tiny_hybrid_decoder_layout().unwrap(),
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Enabled,
        tiny_cache_capacity(),
        0,
    )
    .unwrap();

    assert_eq!(
        [
            layout.workspace.nvfp4_inputs.packed_code_rows.byte_count,
            layout.workspace.nvfp4_inputs.block_scale_rows.byte_count,
        ],
        [0, 0]
    );
}
