#ifndef MIST_KERNEL_ARGUMENTS_CUH
#define MIST_KERNEL_ARGUMENTS_CUH

#include <cstdint>

namespace mist {

template <typename Element>
struct AssignmentGroupedRowIndices {
    Element* elements;
};

template <typename Element>
struct BranchRows {
    Element* elements;
};

template <typename Element>
struct GroupedRowTokenIndices {
    Element* elements;
};

struct AttentionScale {
    double value;
};

template <typename Element>
struct DecaysToChunkEnd {
    Element* elements;
};

template <typename Element>
struct BetaInputs {
    Element* elements;
};

struct BetaInputTokenRowColumnCount {
    std::uint32_t value;
};

template <typename Element>
struct BlockScaleRows {
    Element* elements;
};

struct CellElementCount {
    std::uint32_t value;
};

struct ChannelCount {
    std::uint32_t value;
};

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

struct DestinationRowCount {
    std::uint32_t value;
};

struct ConvolutionKernelSize {
    std::uint32_t value;
};

struct ConvolutionTokenChunkCount {
    std::uint32_t value;
};

template <typename Element>
struct ConvolutionTokenChunks {
    Element* elements;
};

template <typename Element>
struct DecaysSinceChunkStart {
    Element* elements;
};

template <typename Element>
struct DeltaRuleChunks {
    Element* elements;
};

template <typename Element>
struct DecayInputs {
    Element* elements;
};

struct DecayInputTokenRowColumnCount {
    std::uint32_t value;
};

template <typename Element>
struct DecayRates {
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

struct ExpertCount {
    std::uint32_t value;
};

template <typename Element>
struct ExpertOutputRows {
    Element* elements;
};

template <typename Element>
struct ExpertTileCount {
    Element* elements;
};

template <typename Element>
struct ExpertTileExperts {
    Element* elements;
};

template <typename Element>
struct ExpertTileFirstRows {
    Element* elements;
};

template <typename Element>
struct ExpertTileRowCounts {
    Element* elements;
};

struct ExpertsPerToken {
    std::uint32_t value;
};

struct FirstBetaInputColumn {
    std::uint32_t value;
};

struct FirstDecayInputColumn {
    std::uint32_t value;
};

struct FirstGateColumn {
    std::uint32_t value;
};

struct FirstInputColumn {
    std::uint32_t value;
};

struct FirstOpenChunkKeysFragment {
    std::uint32_t value;
};

struct FirstKeyColumn {
    std::uint32_t value;
};

struct FirstOpenChunkRowsFragment {
    std::uint32_t value;
};

struct FirstRecurrentStateFragment {
    std::uint32_t value;
};

struct FirstRouterLogitColumn {
    std::uint32_t value;
};

struct FirstUpColumn {
    std::uint32_t value;
};

struct FirstValueColumn {
    std::uint32_t value;
};

template <typename Element>
struct GateRows {
    Element* elements;
};

struct GateTokenRowColumnCount {
    std::uint32_t value;
};

struct HeadColumnCount {
    std::uint32_t value;
};

struct InputColumnCount {
    std::uint32_t value;
};

struct InputTokenRowColumnCount {
    std::uint32_t value;
};

template <typename Element>
struct KeyCells {
    Element* elements;
};

struct KeySplitThreadBlocksPerToken {
    std::uint32_t value;
};

template <typename Element>
struct KeyCoefficients {
    Element* elements;
};

template <typename Element>
struct KeySplitFoldCounters {
    Element* elements;
};

template <typename Element>
struct KeySplitPartialScoreMaxima {
    Element* elements;
};

template <typename Element>
struct KeySplitPartialWeightedValues {
    Element* elements;
};

template <typename Element>
struct KeySplitPartialWeightSums {
    Element* elements;
};

template <typename Element>
struct KeyScale {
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

template <typename Element>
struct KeyNormScale {
    Element* elements;
};

struct KeyNormEpsilon {
    double value;
};

struct KvPageCount {
    std::uint32_t value;
};

struct ElementsPerKvPage {
    std::uint32_t value;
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

template <typename Element>
struct NormalizedRows {
    Element* elements;
};

template <typename Element>
struct NormalizedAndRotatedKeys {
    Element* elements;
};

template <typename Element>
struct NormalizedAndRotatedQueries {
    Element* elements;
};

struct OutputColumnCount {
    std::uint32_t value;
};

template <typename Element>
struct OutputChannelScales {
    Element* elements;
};

template <typename Element>
struct TokenScales {
    Element* elements;
};

struct Nvfp4InputGlobalScale {
    float global_scale;
    float reciprocal_global_scale;
};

template <typename Element>
struct AccumulatorScale {
    Element* elements;
};

template <typename Element>
struct PackedInputRows {
    Element* elements;
};

template <typename Element>
struct InputBlockScaleRows {
    Element* elements;
};

template <typename Element>
struct WeightCodeRows {
    Element* elements;
};

template <typename Element>
struct WeightRows {
    Element* elements;
};

struct OutputColumnsPerAccumulatorScale {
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

template <typename Element>
struct QueryNormScale {
    Element* elements;
};

struct QueryNormEpsilon {
    double value;
};

template <typename Element>
struct QueryCoefficients {
    Element* elements;
};

struct QueryHeadCount {
    std::uint32_t value;
};

struct QueryKeyHeadCount {
    std::uint32_t value;
};

template <typename Element>
struct RecurrentStateFragments {
    Element* elements;
};

struct MidSegmentSnapshotSaves {
    const std::uint32_t* sequence_snapshot_starts;
    const std::uint32_t* sequence_snapshot_counts;
    const std::uint32_t* snapshot_token_counts_in_segment;
    float* const* fragments;
    std::uint32_t snapshot_capacity;
};

struct RecurrentStateFragmentsPerSequenceSlot {
    std::uint32_t value;
};

template <typename Element>
struct ResidualRows {
    Element* elements;
};

struct RotatedPairCount {
    std::uint32_t value;
};

template <typename Element>
struct RotaryCosines {
    Element* elements;
};

template <typename Element>
struct RotaryInverseFrequencies {
    Element* elements;
};

template <typename Element>
struct RotarySines {
    Element* elements;
};

struct RouterLogitTokenRowColumnCount {
    std::uint32_t value;
};

template <typename Element>
struct RouterLogits {
    Element* elements;
};

struct RowCount {
    std::uint32_t value;
};

struct ScalesPerRow {
    std::uint32_t value;
};

struct SequenceCount {
    std::uint32_t value;
};

struct SegmentChunk {
    std::uint32_t sequence;
    std::uint32_t chunk_of_segment;
};

struct SequenceSlotCount {
    std::uint32_t value;
};

template <typename Element>
struct SequenceSlots {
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

struct SharedExpertGateLogitColumn {
    std::uint32_t value;
};

struct SharedExpertGateLogitTokenRowColumnCount {
    std::uint32_t value;
};

template <typename Element>
struct SharedExpertGateLogits {
    Element* elements;
};

template <typename Element>
struct SumRows {
    Element* elements;
};

struct TokenCount {
    std::uint32_t value;
};

template <typename Element>
struct TokenKeySplitOffsets {
    Element* elements;
};

struct AttentionQueryTile {
    std::uint32_t first_token;
    std::uint32_t token_count;
};

template <typename Element>
struct TokenExpertRoutingWeights {
    Element* elements;
};

template <typename Element>
struct TokenExperts {
    Element* elements;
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

struct UpTokenRowColumnCount {
    std::uint32_t value;
};

template <typename Element>
struct ValueCells {
    Element* elements;
};

template <typename Element>
struct ValueScale {
    Element* elements;
};

struct ValueDimension {
    std::uint32_t value;
};

struct ValueHeadCount {
    std::uint32_t value;
};

struct ValueTokenRowColumnCount {
    std::uint32_t value;
};

template <typename Element>
struct Values {
    Element* elements;
};

template <typename Element>
struct PairedBf16InputRows {
    Element* elements;
};

template <typename Element>
struct PairedBf16Weight {
    Element* elements;
};

struct PairedBf16OutputColumnCount {
    std::uint32_t value;
};

template <typename Element>
struct PairedBf16OutputRows {
    Element* elements;
};

}

#endif
