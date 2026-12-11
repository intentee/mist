use mist_cuda_arena_layout::cuda_kv_page_pool::CudaKvPagePool;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_arena_layout_tests::tiny_hybrid_decoder_layout::tiny_hybrid_decoder_layout;
use mist_cuda_arena_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_arena_layout_tests::tiny_token_granularity::tiny_token_granularity;

#[test]
fn kv_page_pool_holds_the_architecture_bytes_per_kv_page() {
    let CudaKvPagePool {
        region,
        bytes_per_kv_page,
        kv_page_count,
        ..
    } = CudaMemoryLayout::new(
        &tiny_hybrid_decoder_layout().unwrap(),
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Enabled,
        tiny_cache_capacity(),
        1024,
    )
    .unwrap()
    .kv_page_pool;
    let expected_bytes_per_kv_page =
        2 * 4 * 2 * u64::from(tiny_token_granularity().tokens_per_kv_page.get());

    assert_eq!(
        [
            bytes_per_kv_page.get(),
            u64::try_from(region.byte_count).unwrap(),
            u64::from(kv_page_count.get()),
        ],
        [
            expected_bytes_per_kv_page,
            expected_bytes_per_kv_page * 3,
            3,
        ]
    );
}
