use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_memory_layout_error::CudaMemoryLayoutError;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_qwen3_5_decoder_layout::tiny_qwen3_5_decoder_layout;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;

#[test]
fn kv_page_past_the_pool_is_rejected() {
    let pool = CudaMemoryLayout::new(
        &tiny_qwen3_5_decoder_layout().unwrap(),
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        tiny_cache_capacity(),
        0,
    )
    .unwrap()
    .kv_page_pool;
    let bytes_per_kv_page = usize::try_from(pool.bytes_per_kv_page.get()).unwrap();

    assert_eq!(
        [pool.kv_page_region(2), pool.kv_page_region(3)],
        [
            Ok(CudaDeviceRegion {
                device_pointer: pool.region.device_pointer
                    + u64::try_from(2 * bytes_per_kv_page).unwrap(),
                byte_count: bytes_per_kv_page,
            }),
            Err(CudaMemoryLayoutError::KvPageOutsidePool {
                kv_page: 3,
                kv_page_count: pool.kv_page_count,
            }),
        ]
    );
}
