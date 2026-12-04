use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_memory_layout::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_layout_scope::CudaLayoutScope;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_qwen3_5_decoder_layout::tiny_qwen3_5_decoder_layout;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;

#[test]
fn single_layer_whose_kv_slices_exceed_the_whole_model_kv_page_is_rejected() {
    let decoder_layout = tiny_qwen3_5_decoder_layout().unwrap();
    let full_attention_bytes_per_kv_page = CudaMemoryLayout::new(
        &decoder_layout,
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Disabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        tiny_cache_capacity(),
        0,
    )
    .unwrap()
    .kv_page_pool
    .bytes_per_kv_page;
    let whole_model_bytes_per_kv_page =
        NonZeroU64::new(full_attention_bytes_per_kv_page.get() - 1).unwrap();

    assert_eq!(
        CudaMemoryLayout::of_weights_and_workspace(
            &decoder_layout
                .single_layer(3, NonZeroU32::new(4).unwrap())
                .unwrap(),
            tiny_step_capacity(),
            tiny_token_granularity(),
            CudaLogitReadout::Disabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
            CudaLayoutScope::SingleLayer(CudaActivationStoreAndKvPageSize {
                activation_store: CudaDeviceRegion {
                    device_pointer: 4096,
                    byte_count: 64,
                },
                whole_model_bytes_per_kv_page,
            }),
            1 << 20,
        ),
        Err(
            CudaMemoryLayoutError::SingleLayerKvSlicesExceedWholeModelKvPage {
                single_layer_bytes_per_kv_page: full_attention_bytes_per_kv_page.get(),
                whole_model_bytes_per_kv_page,
            }
        )
    );
}
