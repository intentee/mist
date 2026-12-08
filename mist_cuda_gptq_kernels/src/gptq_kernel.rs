use std::ffi::CStr;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! gptq_kernel_cubins_and_function_names {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl GptqKernel {
            #[must_use]
            pub const fn cubin(self) -> &'static [u8] {
                match self {
                    $(Self::$variant => {
                        include_bytes!(concat!(env!("OUT_DIR"), "/", $kernel_name, ".cubin"))
                    })*
                }
            }

            #[must_use]
            pub const fn function_name(self) -> &'static CStr {
                match self {
                    $(Self::$variant => kernel_function_name!($kernel_name),)*
                }
            }
        }
    };
}

gptq_kernel_cubins_and_function_names!([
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

impl GptqKernel {
    #[must_use]
    pub const fn all() -> [Self; 7] {
        [
            Self::AccumulateGptqBlockErrorsIntoPendingUpdates,
            Self::FactorCholeskyDiagonalBlock,
            Self::RoundDoublesToFloats,
            Self::SolveCholeskyPanel,
            Self::SweepGptqColumnBlockToFp8E4m3,
            Self::SweepGptqColumnBlockToNvfp4,
            Self::UpdateCholeskyTrailingRows,
        ]
    }

    #[must_use]
    pub const fn ordinal(self) -> usize {
        match self {
            Self::AccumulateGptqBlockErrorsIntoPendingUpdates => 0,
            Self::FactorCholeskyDiagonalBlock => 1,
            Self::RoundDoublesToFloats => 2,
            Self::SolveCholeskyPanel => 3,
            Self::SweepGptqColumnBlockToFp8E4m3 => 4,
            Self::SweepGptqColumnBlockToNvfp4 => 5,
            Self::UpdateCholeskyTrailingRows => 6,
        }
    }
}

#[cfg(test)]
mod tests {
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
