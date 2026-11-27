#pragma once

static_assert(
    __CUDACC_VER_MAJOR__ == MIST_CUDA_TOOLKIT_MAJOR && __CUDACC_VER_MINOR__ == MIST_CUDA_TOOLKIT_MINOR,
    "the kernels are compiled by the pinned CUDA toolkit");
