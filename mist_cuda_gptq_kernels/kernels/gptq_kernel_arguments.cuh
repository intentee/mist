#ifndef MIST_GPTQ_KERNEL_ARGUMENTS_CUH
#define MIST_GPTQ_KERNEL_ARGUMENTS_CUH

#include <cstdint>

namespace mist {

struct BlockEnd {
    std::uint32_t value;
};

struct BlockStart {
    std::uint32_t value;
};

struct ColumnCount {
    std::uint32_t value;
};

struct ColumnsPerScale {
    std::uint32_t value;
};

struct RowCount {
    std::uint32_t value;
};

struct ScalesPerRow {
    std::uint32_t value;
};

}

#endif
