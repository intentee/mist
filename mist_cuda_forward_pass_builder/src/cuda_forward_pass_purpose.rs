use mist_cuda_memory_layout::cuda_activation_store_and_kv_page_size::CudaActivationStoreAndKvPageSize;
use mist_cuda_memory_layout::cuda_layout_scope::CudaLayoutScope;

use crate::cuda_calibration_statistic_regions::CudaCalibrationStatisticRegions;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaForwardPassPurpose {
    Serving,
    CalibrationStatistics {
        activation_store_and_kv_page_size: CudaActivationStoreAndKvPageSize,
        statistics: CudaCalibrationStatisticRegions,
    },
    ActivationStoreAdvanceToNextLayer {
        activation_store_and_kv_page_size: CudaActivationStoreAndKvPageSize,
    },
}

impl CudaForwardPassPurpose {
    #[must_use]
    pub const fn layout_scope(&self) -> CudaLayoutScope {
        match self {
            Self::Serving => CudaLayoutScope::WholeModel,
            Self::CalibrationStatistics {
                activation_store_and_kv_page_size,
                ..
            }
            | Self::ActivationStoreAdvanceToNextLayer {
                activation_store_and_kv_page_size,
            } => CudaLayoutScope::SingleLayer(*activation_store_and_kv_page_size),
        }
    }
}
