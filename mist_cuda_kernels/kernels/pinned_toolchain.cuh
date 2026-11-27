#ifndef MIST_PINNED_TOOLCHAIN_CUH
#define MIST_PINNED_TOOLCHAIN_CUH

static_assert(
    CUDART_VERSION == MIST_CUDART_VERSION,
    "the kernels are compiled against the pinned CUDA toolkit");

#if defined(__clang__) && !defined(__NVCC__)
static_assert(
    __clang_major__ == MIST_CLANG_MAJOR && __clang_minor__ == MIST_CLANG_MINOR &&
        __clang_patchlevel__ == MIST_CLANG_PATCHLEVEL,
    "the kernels are linted by the pinned clang");
#endif

#endif
