#ifndef MIST_CHOLESKY_BLOCK_CUH
#define MIST_CHOLESKY_BLOCK_CUH

#include <cstdint>

namespace mist {

constexpr std::uint32_t cholesky_block_columns = MIST_CHOLESKY_BLOCK_COLUMNS;

__device__ inline std::uint64_t matrix_offset(const std::uint32_t row, const std::uint32_t column, const std::uint32_t column_count)
{
    return (static_cast<std::uint64_t>(row) * column_count) + column;
}

}

#endif
