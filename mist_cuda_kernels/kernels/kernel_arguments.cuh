#ifndef MIST_KERNEL_ARGUMENTS_CUH
#define MIST_KERNEL_ARGUMENTS_CUH

#include <cstdint>

namespace mist {

template <typename Element>
struct ALogs {
    Element* elements;
};

struct AttentionScale {
    double value;
};

template <typename Element>
struct BetaInputs {
    Element* elements;
};

template <typename Element>
struct BlockScaleRows {
    Element* elements;
};

struct CellCount {
    std::uint32_t value;
};

struct ChannelCount {
    std::uint32_t value;
};

struct ColumnCount {
    std::uint32_t value;
};

struct ConvolutionKernelSize {
    std::uint32_t value;
};

template <typename Element>
struct DecayInputs {
    Element* elements;
};

template <typename Element>
struct DtBiases {
    Element* elements;
};

struct ElementCount {
    std::uint32_t value;
};

struct EmbeddingRowCount {
    std::uint32_t value;
};

struct Epsilon {
    double value;
};

template <typename Element>
struct GateRows {
    Element* elements;
};

template <typename Element>
struct GlobalScale {
    Element* elements;
};

struct HeadColumnCount {
    std::uint32_t value;
};

struct InputColumnCount {
    std::uint32_t value;
};

template <typename Element>
struct KeyCells {
    Element* elements;
};

struct KeyDimension {
    std::uint32_t value;
};

struct KeyValueHeadCount {
    std::uint32_t value;
};

template <typename Element>
struct Keys {
    Element* elements;
};

struct LowRankUpdateRank {
    std::uint32_t value;
};

struct LowRankUpdateScale {
    double value;
};

template <typename Element>
struct NewKeys {
    Element* elements;
};

template <typename Element>
struct NewValues {
    Element* elements;
};

struct NormalizedRowScale {
    double value;
};

struct OutputColumnCount {
    std::uint32_t value;
};

template <typename Element>
struct PackedWeightRows {
    Element* elements;
};

struct PageTableEntryCount {
    std::uint32_t value;
};

struct PageTableOffset {
    std::uint32_t value;
};

template <typename Element>
struct Queries {
    Element* elements;
};

struct QueryKeyHeadCount {
    std::uint32_t value;
};

struct RotatedPairCount {
    std::uint32_t value;
};

struct RowCount {
    std::uint32_t value;
};

template <typename Element>
struct SequenceStateSlots {
    Element* elements;
};

template <typename Element>
struct SequenceTokenCounts {
    Element* elements;
};

template <typename Element>
struct SequenceTokenStarts {
    Element* elements;
};

struct StateSlotCount {
    std::uint32_t value;
};

struct TokenCount {
    std::uint32_t value;
};

template <typename Element>
struct TokenPageTableOffsets {
    Element* elements;
};

template <typename Element>
struct TokenPositions {
    Element* elements;
};

struct TokensPerPage {
    std::uint32_t value;
};

template <typename Element>
struct UpRows {
    Element* elements;
};

template <typename Element>
struct ValueCells {
    Element* elements;
};

struct ValueHeadCount {
    std::uint32_t value;
};

struct ValueDimension {
    std::uint32_t value;
};

template <typename Element>
struct Values {
    Element* elements;
};

}

#endif
