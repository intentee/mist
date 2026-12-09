use mist_cuda_loaded_kernels::cuda_kernel_image::CudaKernelImage;
use mist_cuda_loaded_kernels::kernel_dynamic_shared_memory::KernelDynamicSharedMemory;
use mist_cuda_loaded_kernels::loadable_cuda_kernel::LoadableCudaKernel;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! loadable_gptq_kernels {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl LoadableCudaKernel for GptqKernel {
            fn all() -> &'static [Self] {
                &[$(Self::$variant,)*]
            }

            fn image(self) -> CudaKernelImage {
                CudaKernelImage {
                    cubin: match self {
                        $(Self::$variant => {
                            include_bytes!(concat!(env!("OUT_DIR"), "/", $kernel_name, ".cubin"))
                        })*
                    },
                    function_name: match self {
                        $(Self::$variant => kernel_function_name!($kernel_name),)*
                    },
                    dynamic_shared_memory: KernelDynamicSharedMemory::Unused,
                }
            }

            fn ordinal(self) -> usize {
                self as usize
            }
        }
    };
}

loadable_gptq_kernels!([
    AccumulateGptqBlockErrorsIntoPendingUpdates => "accumulate_gptq_block_errors_into_pending_updates",
    FactorCholeskyDiagonalBlock => "factor_cholesky_diagonal_block",
    RoundDoublesToFloats => "round_doubles_to_floats",
    SolveCholeskyPanel => "solve_cholesky_panel",
    SweepGptqColumnBlockToFp8E4m3 => "sweep_gptq_column_block_to_fp8_e4m3",
    SweepGptqColumnBlockToNvfp4 => "sweep_gptq_column_block_to_nvfp4",
    UpdateCholeskyTrailingRows => "update_cholesky_trailing_rows",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GptqKernel {
    AccumulateGptqBlockErrorsIntoPendingUpdates,
    FactorCholeskyDiagonalBlock,
    RoundDoublesToFloats,
    SolveCholeskyPanel,
    SweepGptqColumnBlockToFp8E4m3,
    SweepGptqColumnBlockToNvfp4,
    UpdateCholeskyTrailingRows,
}

#[cfg(test)]
mod tests {
    use mist_cuda_loaded_kernels::loadable_cuda_kernel::LoadableCudaKernel;

    use super::GptqKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            GptqKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
