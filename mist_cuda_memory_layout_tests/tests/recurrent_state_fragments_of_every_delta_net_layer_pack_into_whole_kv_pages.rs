use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::cuda_recurrent_state_fragment_map::CudaRecurrentStateFragmentMap;
use mist_cuda_memory_layout::cuda_recurrent_state_fragment_placement::CudaRecurrentStateFragmentPlacement;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_qwen3_5_decoder_layout::tiny_qwen3_5_decoder_layout;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_tokens_per_kv_page::tiny_tokens_per_kv_page;

#[test]
fn recurrent_state_fragments_of_every_delta_net_layer_pack_into_whole_kv_pages() {
    let placement = |[ordinal_among_recurrent_state_pages, byte_offset_in_kv_page]: [u64; 2]| {
        CudaRecurrentStateFragmentPlacement {
            ordinal_among_recurrent_state_pages: u32::try_from(ordinal_among_recurrent_state_pages)
                .unwrap(),
            byte_offset_in_kv_page,
        }
    };

    assert_eq!(
        CudaMemoryLayout::new(
            &tiny_qwen3_5_decoder_layout().unwrap(),
            tiny_step_capacity(),
            tiny_tokens_per_kv_page(),
            CudaLogitReadout::Enabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
            tiny_cache_capacity(),
            0,
        )
        .unwrap()
        .recurrent_state_fragment_map,
        CudaRecurrentStateFragmentMap {
            placements: [
                [0, 0],
                [0, 256],
                [0, 512],
                [0, 768],
                [1, 0],
                [1, 256],
                [1, 512],
                [1, 768],
                [2, 0],
            ]
            .map(placement)
            .to_vec(),
            kv_pages_per_recurrent_state: 3,
        }
    );
}
