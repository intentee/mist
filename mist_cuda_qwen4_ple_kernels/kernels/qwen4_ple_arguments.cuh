#ifndef MIST_QWEN4_PLE_ARGUMENTS_CUH
#define MIST_QWEN4_PLE_ARGUMENTS_CUH

#include <cstdint>

namespace mist {

struct PleWeightScale {
    float value;
};

struct PleEmbedDim {
    std::uint32_t value;
};

struct PleStreamCount {
    std::uint32_t value;
};

struct PleHiddenSize {
    std::uint32_t value;
};

struct PleConvDilation {
    std::uint32_t value;
};

struct PleDeferStateUpdate {
    std::uint32_t value;
};

template <typename Element>
struct PleKeyNormed {
    Element* elements;
};

template <typename Element>
struct PleQueryNormed {
    Element* elements;
};

template <typename Element>
struct PleValueRows {
    Element* elements;
};

template <typename Element>
struct PleGatedValueRows {
    Element* elements;
};

template <typename Element>
struct PleConvWeights {
    Element* elements;
};

template <typename Element>
struct PleConvStates {
    Element* elements;
};

template <typename Element>
struct PleHiddenStatesIo {
    Element* elements;
};

}

#endif
