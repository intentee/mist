#ifndef MIST_KV_CELL_CUH
#define MIST_KV_CELL_CUH

#include <cstdint>

#include "kernel_arguments.cuh"

namespace mist {

__device__ inline std::uint64_t kv_cell_first_element(
    const std::uint32_t* const page_table,
    const PageTableEntryCount page_table_entry_count,
    const PageTableOffset page_table_offset,
    const std::uint32_t position,
    const TokensPerPage tokens_per_page,
    const KvPageCount kv_page_count,
    const ElementsPerKvPage elements_per_kv_page,
    const CellElementCount cell_element_count)
{
    const std::uint64_t page_table_entry =
        static_cast<std::uint64_t>(page_table_offset.value) + (position / tokens_per_page.value);

    if (page_table_entry >= page_table_entry_count.value) {
        __trap();
    }

    const std::uint32_t kv_page = page_table[page_table_entry];

    if (kv_page >= kv_page_count.value) {
        __trap();
    }

    return (static_cast<std::uint64_t>(kv_page) * elements_per_kv_page.value) +
           (static_cast<std::uint64_t>(position % tokens_per_page.value) * cell_element_count.value);
}

}

#endif
