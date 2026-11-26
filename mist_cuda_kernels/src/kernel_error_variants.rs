use mist_cuda_driver_api::cuda_status::CudaStatus;

use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;

#[derive(Clone, Copy, Debug)]
pub struct KernelErrorVariants {
    pub module_not_loaded: fn(CudaStatus) -> CudaKernelsError,
    pub function_not_found: fn(CudaStatus) -> CudaKernelsError,
    pub not_launched: fn(CudaStatus) -> CudaKernelsError,
    pub not_completed: fn(CudaStatus) -> CudaKernelsError,
    pub module_not_unloaded: fn(CudaStatus) -> CudaKernelsError,
}

impl KernelErrorVariants {
    pub const fn of(kernel: CudaKernel) -> Self {
        match kernel {
            CudaKernel::AddElements => Self {
                module_not_loaded: CudaKernelsError::AddElementsModuleNotLoaded,
                function_not_found: CudaKernelsError::AddElementsFunctionNotFound,
                not_launched: CudaKernelsError::AddElementsNotLaunched,
                not_completed: CudaKernelsError::AddElementsNotCompleted,
                module_not_unloaded: CudaKernelsError::AddElementsModuleNotUnloaded,
            },
            CudaKernel::AttendHeads => Self {
                module_not_loaded: CudaKernelsError::AttendHeadsModuleNotLoaded,
                function_not_found: CudaKernelsError::AttendHeadsFunctionNotFound,
                not_launched: CudaKernelsError::AttendHeadsNotLaunched,
                not_completed: CudaKernelsError::AttendHeadsNotCompleted,
                module_not_unloaded: CudaKernelsError::AttendHeadsModuleNotUnloaded,
            },
            CudaKernel::CausalConvolveChannels => Self {
                module_not_loaded: CudaKernelsError::CausalConvolveChannelsModuleNotLoaded,
                function_not_found: CudaKernelsError::CausalConvolveChannelsFunctionNotFound,
                not_launched: CudaKernelsError::CausalConvolveChannelsNotLaunched,
                not_completed: CudaKernelsError::CausalConvolveChannelsNotCompleted,
                module_not_unloaded: CudaKernelsError::CausalConvolveChannelsModuleNotUnloaded,
            },
            CudaKernel::GatedDeltaRuleHeads => Self {
                module_not_loaded: CudaKernelsError::GatedDeltaRuleHeadsModuleNotLoaded,
                function_not_found: CudaKernelsError::GatedDeltaRuleHeadsFunctionNotFound,
                not_launched: CudaKernelsError::GatedDeltaRuleHeadsNotLaunched,
                not_completed: CudaKernelsError::GatedDeltaRuleHeadsNotCompleted,
                module_not_unloaded: CudaKernelsError::GatedDeltaRuleHeadsModuleNotUnloaded,
            },
            CudaKernel::GatedRmsNormRows => Self {
                module_not_loaded: CudaKernelsError::GatedRmsNormRowsModuleNotLoaded,
                function_not_found: CudaKernelsError::GatedRmsNormRowsFunctionNotFound,
                not_launched: CudaKernelsError::GatedRmsNormRowsNotLaunched,
                not_completed: CudaKernelsError::GatedRmsNormRowsNotCompleted,
                module_not_unloaded: CudaKernelsError::GatedRmsNormRowsModuleNotUnloaded,
            },
            CudaKernel::GatherEmbeddingRows => Self {
                module_not_loaded: CudaKernelsError::GatherEmbeddingRowsModuleNotLoaded,
                function_not_found: CudaKernelsError::GatherEmbeddingRowsFunctionNotFound,
                not_launched: CudaKernelsError::GatherEmbeddingRowsNotLaunched,
                not_completed: CudaKernelsError::GatherEmbeddingRowsNotCompleted,
                module_not_unloaded: CudaKernelsError::GatherEmbeddingRowsModuleNotUnloaded,
            },
            CudaKernel::L2NormalizeRows => Self {
                module_not_loaded: CudaKernelsError::L2NormalizeRowsModuleNotLoaded,
                function_not_found: CudaKernelsError::L2NormalizeRowsFunctionNotFound,
                not_launched: CudaKernelsError::L2NormalizeRowsNotLaunched,
                not_completed: CudaKernelsError::L2NormalizeRowsNotCompleted,
                module_not_unloaded: CudaKernelsError::L2NormalizeRowsModuleNotUnloaded,
            },
            CudaKernel::LinearRows => Self {
                module_not_loaded: CudaKernelsError::LinearRowsModuleNotLoaded,
                function_not_found: CudaKernelsError::LinearRowsFunctionNotFound,
                not_launched: CudaKernelsError::LinearRowsNotLaunched,
                not_completed: CudaKernelsError::LinearRowsNotCompleted,
                module_not_unloaded: CudaKernelsError::LinearRowsModuleNotUnloaded,
            },
            CudaKernel::LogitRows => Self {
                module_not_loaded: CudaKernelsError::LogitRowsModuleNotLoaded,
                function_not_found: CudaKernelsError::LogitRowsFunctionNotFound,
                not_launched: CudaKernelsError::LogitRowsNotLaunched,
                not_completed: CudaKernelsError::LogitRowsNotCompleted,
                module_not_unloaded: CudaKernelsError::LogitRowsModuleNotUnloaded,
            },
            CudaKernel::RmsNormRows => Self {
                module_not_loaded: CudaKernelsError::RmsNormRowsModuleNotLoaded,
                function_not_found: CudaKernelsError::RmsNormRowsFunctionNotFound,
                not_launched: CudaKernelsError::RmsNormRowsNotLaunched,
                not_completed: CudaKernelsError::RmsNormRowsNotCompleted,
                module_not_unloaded: CudaKernelsError::RmsNormRowsModuleNotUnloaded,
            },
            CudaKernel::RotateHeads => Self {
                module_not_loaded: CudaKernelsError::RotateHeadsModuleNotLoaded,
                function_not_found: CudaKernelsError::RotateHeadsFunctionNotFound,
                not_launched: CudaKernelsError::RotateHeadsNotLaunched,
                not_completed: CudaKernelsError::RotateHeadsNotCompleted,
                module_not_unloaded: CudaKernelsError::RotateHeadsModuleNotUnloaded,
            },
            CudaKernel::SigmoidGateElements => Self {
                module_not_loaded: CudaKernelsError::SigmoidGateElementsModuleNotLoaded,
                function_not_found: CudaKernelsError::SigmoidGateElementsFunctionNotFound,
                not_launched: CudaKernelsError::SigmoidGateElementsNotLaunched,
                not_completed: CudaKernelsError::SigmoidGateElementsNotCompleted,
                module_not_unloaded: CudaKernelsError::SigmoidGateElementsModuleNotUnloaded,
            },
            CudaKernel::SwigluElements => Self {
                module_not_loaded: CudaKernelsError::SwigluElementsModuleNotLoaded,
                function_not_found: CudaKernelsError::SwigluElementsFunctionNotFound,
                not_launched: CudaKernelsError::SwigluElementsNotLaunched,
                not_completed: CudaKernelsError::SwigluElementsNotCompleted,
                module_not_unloaded: CudaKernelsError::SwigluElementsModuleNotUnloaded,
            },
            CudaKernel::WriteKeyValueSlots => Self {
                module_not_loaded: CudaKernelsError::WriteKeyValueSlotsModuleNotLoaded,
                function_not_found: CudaKernelsError::WriteKeyValueSlotsFunctionNotFound,
                not_launched: CudaKernelsError::WriteKeyValueSlotsNotLaunched,
                not_completed: CudaKernelsError::WriteKeyValueSlotsNotCompleted,
                module_not_unloaded: CudaKernelsError::WriteKeyValueSlotsModuleNotUnloaded,
            },
        }
    }
}
