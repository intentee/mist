use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! logit_sampling_kernel_family {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl CudaKernelFamily for LogitSamplingKernel {
            fn all() -> &'static [Self] {
                &[$(Self::$variant,)*]
            }

            fn image(self) -> EmbeddedKernelCubin {
                EmbeddedKernelCubin {
                    cubin: match self {
                        $(Self::$variant => {
                            include_bytes!(concat!(env!("OUT_DIR"), "/", $kernel_name, ".cubin"))
                        })*
                    },
                    function_name: match self {
                        $(Self::$variant => kernel_function_name!($kernel_name),)*
                    },
                    dynamic_shared_memory: DynamicSharedMemorySizing::Unused,
                }
            }

            fn ordinal(self) -> usize {
                self as usize
            }
        }
    };
}

logit_sampling_kernel_family!([
    SampleLogitRows => "sample_logit_rows",
    SampleLogitRowsFromPass1 => "sample_logit_rows_from_pass1",
    SampleLogitRowsSplitPass1 => "sample_logit_rows_split_pass1",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LogitSamplingKernel {
    SampleLogitRows,
    SampleLogitRowsFromPass1,
    SampleLogitRowsSplitPass1,
}

#[cfg(test)]
mod tests {
    use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;

    use super::LogitSamplingKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            LogitSamplingKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
