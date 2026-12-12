#ifndef MIST_QWEN4_HYPER_CONNECTION_ARGUMENTS_CUH
#define MIST_QWEN4_HYPER_CONNECTION_ARGUMENTS_CUH

#include <cstdint>

namespace mist {

struct HyperStreamCount {
    std::uint32_t value;
};

struct HyperHiddenSize {
    std::uint32_t value;
};

struct HyperGroupCount {
    std::uint32_t value;
};

struct HyperGroupSize {
    std::uint32_t value;
};

struct HyperLowRank {
    std::uint32_t value;
};

struct HyperScaleFactor {
    float value;
};

template <typename Element>
struct HyperLowRankRows {
    Element* elements;
};

template <typename Element>
struct HyperMixLogits {
    Element* elements;
};

template <typename Element>
struct HyperNormedStreams {
    Element* elements;
};

template <typename Element>
struct HyperMixDownWeight {
    Element* elements;
};

template <typename Element>
struct HyperMixUpWeight {
    Element* elements;
};

template <typename Element>
struct HyperBlockInjectWeight {
    Element* elements;
};

template <typename Element>
struct HyperBlockOutput {
    Element* elements;
};

}

#endif
