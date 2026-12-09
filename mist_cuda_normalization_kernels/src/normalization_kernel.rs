use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! normalization_kernel_family {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl CudaKernelFamily for NormalizationKernel {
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

normalization_kernel_family!([
    AddRmsNormAndQuantizeFp8E4m3 => "add_rms_norm_and_quantize_fp8_e4m3_rows",
    AddRmsNormAndQuantizeNvfp4 => "add_rms_norm_and_quantize_nvfp4_rows",
    AddRmsNorm => "add_rms_norm_rows",
    F32LayerNorm => "f32_layer_norm_rows",
    GatedRmsNorm => "gated_rms_norm_rows",
    LayerNorm => "layer_norm_rows",
    RmsNorm => "rms_norm_rows",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NormalizationKernel {
    AddRmsNormAndQuantizeFp8E4m3,
    AddRmsNormAndQuantizeNvfp4,
    AddRmsNorm,
    F32LayerNorm,
    GatedRmsNorm,
    LayerNorm,
    RmsNorm,
}

#[cfg(test)]
mod tests {
    use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;

    use super::NormalizationKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            NormalizationKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
