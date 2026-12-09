use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_dense_projection_kernels::paired_bf16_projection::PairedBf16Projection;
use mist_cuda_dense_projection_kernels::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

use crate::fp8_e4m3_split_output_linear_rows_case::Fp8E4m3SplitOutputLinearRowsCase;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::linear_rows_case::LinearRowsCase;
use crate::paired_output_rows::PairedOutputRows;
use crate::split_output_rows_and_launch_result::SplitOutputRowsAndLaunchResult;

#[derive(Clone, Debug)]
pub struct PairedFp8E4m3AndBf16ProjectionsCase {
    pub fp8_e4m3: Fp8E4m3SplitOutputLinearRowsCase,
    pub bf16: LinearRowsCase,
}

impl PairedFp8E4m3AndBf16ProjectionsCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of a segment count the kernels do not take, of output bytes that are not whole BF16 values, or of a kernel that does not run.
    pub fn output_rows_of_paired_launch(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<PairedOutputRows, KernelFamiliesTestsError> {
        self.fp8_e4m3
            .split_output_rows_of_launch(case_device_memory, kernels, |fp8_e4m3| {
                self.bf16.kernel_output_rows(
                    case_device_memory,
                    &Bf16Dtype,
                    |LinearRows {
                         input_rows,
                         weight,
                         output_column_count,
                         output_rows,
                         ..
                     }| {
                        kernels
                            .dense_projection()
                            .paired_fp8_e4m3_and_bf16_projections(
                                kernels.device(),
                                PairedFp8E4m3AndBf16Projections {
                                    fp8_e4m3,
                                    bf16: PairedBf16Projection {
                                        input_rows,
                                        weight,
                                        output_column_count,
                                        output_rows,
                                    },
                                },
                            )
                            .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)
                    },
                )
            })
            .map(
                |SplitOutputRowsAndLaunchResult {
                     segment_rows,
                     launch_result,
                 }| PairedOutputRows {
                    fp8_e4m3_segment_rows: segment_rows,
                    bf16_rows: launch_result,
                },
            )
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, of a segment count the kernels do not take, of output bytes that are not whole BF16 values, or of a kernel that does not run.
    pub fn output_rows_of_separate_launches(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<PairedOutputRows, KernelFamiliesTestsError> {
        self.fp8_e4m3
            .split_output_rows(case_device_memory, kernels)
            .and_then(|fp8_e4m3_segment_rows| {
                self.bf16
                    .kernel_output_rows(case_device_memory, &Bf16Dtype, |linear_rows| {
                        kernels
                            .dense_projection()
                            .linear_rows(kernels.device(), linear_rows)
                            .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)
                    })
                    .map(|bf16_rows| PairedOutputRows {
                        fp8_e4m3_segment_rows,
                        bf16_rows,
                    })
            })
    }
}
