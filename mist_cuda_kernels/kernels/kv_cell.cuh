#ifndef MIST_KV_CELL_CUH
#define MIST_KV_CELL_CUH

#include <cstdint>

#include "kernel_arguments.cuh"

namespace mist {

__device__ inline std::uint64_t kv_cell(
    const std::uint32_t* const page_table,
    const PageTableEntryCount page_table_entry_count,
    const PageTableOffset page_table_offset,
    const std::uint32_t position,
    const TokensPerPage tokens_per_page,
    const CellCount cell_count)
{
    const std::uint64_t page_table_entry =
        static_cast<std::uint64_t>(page_table_offset.value) + (position / tokens_per_page.value);

    if (page_table_entry >= page_table_entry_count.value) {
        __trap();
    }

    const std::uint64_t cell =
        (static_cast<std::uint64_t>(page_table[page_table_entry]) * tokens_per_page.value) +
        (position % tokens_per_page.value);

    if (cell >= cell_count.value) {
        __trap();
    }

    return cell;
}

}

#endif
