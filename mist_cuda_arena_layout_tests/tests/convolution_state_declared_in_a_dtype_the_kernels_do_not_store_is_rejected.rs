use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_arena_layout_tests::tiny_hybrid_decoder_layout::tiny_hybrid_decoder_layout;
use mist_cuda_arena_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_arena_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_dtype::safetensors_dtype::SafetensorsDtype;
use mist_transformer_decoder_tensor_inventory::decoder_stack_layout::DecoderStackLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_stack_layout::HybridStackLayout;

#[test]
fn convolution_state_declared_in_a_dtype_the_kernels_do_not_store_is_rejected() {
    let mut decoder_layout = tiny_hybrid_decoder_layout().unwrap();

    if let DecoderStackLayout::Hybrid(HybridStackLayout { delta_net, .. }) =
        &mut decoder_layout.layers
    {
        delta_net.convolution_state_dtype = SafetensorsDtype::Bf16;
    }

    assert_eq!(
        CudaMemoryLayout::of_weights_and_workspace(
            &decoder_layout,
            tiny_step_capacity(),
            tiny_token_granularity(),
            CudaLogitReadout::Enabled,
            0
        ),
        Err(CudaMemoryLayoutError::ConvolutionStateDtypeUnsupported {
            declared_dtype: SafetensorsDtype::Bf16,
            kernel_dtype: SafetensorsDtype::F32,
        })
    );
}
