use mist_cuda_kernel_families::kernel_families::KernelFamilies;

use crate::tiny_downloaded_statistics::TinyDownloadedStatistics;

#[derive(Debug)]
pub struct TinyDownloadedStatisticsAndReturnedKernels {
    pub kernels: KernelFamilies,
    pub statistics: TinyDownloadedStatistics,
}
