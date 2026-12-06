#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <vector_types.h>
#include <cuda_fp8.h>

#include "attend_heads.cuh"
#include "kernel_arguments.cuh"
#include "kv_cache_element.cuh"

extern "C" __device__ const std::uint32_t dynamic_shared_memory_bytes = sizeof(mist::AttendHeadsStaging<__nv_fp8_e4m3, 1>);

extern "C" __global__ void __launch_bounds__(mist::attention_threads) attend_heads_over_fp8_e4m3_kv_cells(
    const mist::Queries<const __nv_bfloat16> queries,
    const mist::KeyCells<const __nv_fp8_e4m3> key_cells,
    const mist::ValueCells<const __nv_fp8_e4m3> value_cells,
    const mist::KeyScale<const float> key_scale,
    const mist::ValueScale<const float> value_scale,
    const std::uint32_t* const page_table,
    const mist::PageTableEntryCount page_table_entry_count,
    const mist::TokenPageTableOffsets<const std::uint32_t> token_page_table_offsets,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::AttentionQueryTile* const query_tiles,
    const mist::TokenCount token_count,
    const mist::TokensPerPage tokens_per_page,
    const mist::KvPageCount kv_page_count,
    const mist::ElementsPerKvPage elements_per_kv_page,
    const mist::QueryHeadCount query_head_count,
    const mist::KeyValueHeadCount key_value_head_count,
    const mist::HeadColumnCount head_column_count,
    const mist::AttentionScale scale,
    const mist::KeySplitPartialWeightedValues<float> key_split_partial_weighted_values,
    const mist::KeySplitPartialScoreMaxima<float> key_split_partial_score_maxima,
    const mist::KeySplitPartialWeightSums<float> key_split_partial_weight_sums,
    const mist::KeySplitFoldCounters<std::uint32_t> key_split_fold_counters,
    const mist::TokenKeySplitOffsets<const std::uint32_t> token_key_split_offsets,
    const mist::KeySplitThreadBlocksPerToken key_split_thread_blocks_per_token,
    __nv_bfloat16* const output)
{
    cudaGridDependencySynchronize();

    extern __shared__ __align__(sizeof(uint4)) mist::AttendHeadsStaging<__nv_fp8_e4m3, 1> staging[];

    mist::attend_heads_of(
        staging[0],
        queries,
        key_cells,
        value_cells,
        mist::StaticallyScaledFp8E4m3KvCache {*key_scale.elements, *value_scale.elements},
        page_table,
        page_table_entry_count,
        token_page_table_offsets,
        token_positions,
        query_tiles,
        token_count,
        tokens_per_page,
        kv_page_count,
        elements_per_kv_page,
        query_head_count,
        key_value_head_count,
        head_column_count,
        scale,
        mist::AttentionKeySplitPartials {
            key_split_partial_weighted_values,
            key_split_partial_score_maxima,
            key_split_partial_weight_sums,
            key_split_fold_counters,
            token_key_split_offsets,
            key_split_thread_blocks_per_token,
        },
        output);
}
