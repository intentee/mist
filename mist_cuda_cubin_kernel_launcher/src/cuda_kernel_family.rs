use std::fmt::Debug;

use crate::embedded_kernel_cubin::EmbeddedKernelCubin;

pub trait CudaKernelFamily: Copy + Debug + Eq + 'static {
    fn all() -> &'static [Self];

    fn image(self) -> EmbeddedKernelCubin;

    fn ordinal(self) -> usize;
}
