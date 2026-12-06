#ifndef MIST_DEPENDENT_LAUNCH_CUH
#define MIST_DEPENDENT_LAUNCH_CUH

#include <cstdint>

#include <cuda_device_runtime_api.h>

namespace mist {

struct DependentLaunch {
    std::uint32_t after_dependency_sync;
};

__device__ inline void allow_dependent_launch_if_after_dependency_sync(const DependentLaunch dependent_launch)
{
    if (dependent_launch.after_dependency_sync > 1U) {
        __trap();
    }

    if (dependent_launch.after_dependency_sync == 1U) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
}

}

#endif
