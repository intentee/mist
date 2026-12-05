use mist_cuda_kernels::cuda_kernels::CudaKernels;

use crate::tiny_downloaded_statistics::TinyDownloadedStatistics;

#[derive(Debug)]
pub struct TinyDownloadedStatisticsAndReturnedKernels {
    pub kernels: CudaKernels,
    pub statistics: TinyDownloadedStatistics,
}
