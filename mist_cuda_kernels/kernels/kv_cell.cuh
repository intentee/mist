#pragma once

#include <cstdint>

namespace mist {

__device__ inline std::uint64_t kv_cell(
    const std::uint32_t* const page_table,
    const std::uint32_t page_table_entry_count,
    const std::uint32_t page_table_offset,
    const std::uint32_t position,
    const std::uint32_t tokens_per_page,
    const std::uint32_t cell_count)
{
    const std::uint64_t page_table_entry =
        static_cast<std::uint64_t>(page_table_offset) + position / tokens_per_page;

    if (page_table_entry >= page_table_entry_count) {
        __trap();
    }

    const std::uint64_t cell =
        static_cast<std::uint64_t>(page_table[page_table_entry]) * tokens_per_page +
        position % tokens_per_page;

    if (cell >= cell_count) {
        __trap();
    }

    return cell;
}

}
