use std::fmt::Debug;

use crate::cuda_kernel_image::CudaKernelImage;

pub trait LoadableCudaKernel: Copy + Debug + Eq + 'static {
    fn all() -> &'static [Self];

    fn image(self) -> CudaKernelImage;

    fn ordinal(self) -> usize;
}
