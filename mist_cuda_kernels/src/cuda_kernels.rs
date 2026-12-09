use std::ffi::c_void;

use mist_cuda_activation_quantization_kernels::activation_quantization_kernels::ActivationQuantizationKernels;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_version::CudaVersion;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels::EmbeddingLookupKernels;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels::GatedDeltaRuleKernels;
use mist_cuda_logit_argmax_kernels::logit_argmax_kernels::LogitArgmaxKernels;
use mist_cuda_normalization_kernels::normalization_kernels::NormalizationKernels;
use mist_cuda_paged_attention_kernels::paged_attention_kernels::PagedAttentionKernels;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernels::QuantizationCalibrationKernels;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_cuda_routed_experts_kernels::routed_experts_kernels::RoutedExpertsKernels;
use mist_cuda_swiglu_kernels::swiglu_kernels::SwigluKernels;

use crate::affine_rows::AffineRows;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use crate::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use crate::fp8_e4m3_weight::Fp8E4m3Weight;
use crate::linear_rows::LinearRows;
use crate::low_rank_updated_linear_rows::LowRankUpdatedLinearRows;
use crate::nvfp4_linear_rows::Nvfp4LinearRows;
use crate::nvfp4_linear_tensor_maps::Nvfp4LinearTensorMaps;
use crate::nvfp4_weight::Nvfp4Weight;
use crate::paired_bf16_projection::PairedBf16Projection;
use crate::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use crate::paired_projection_tensor_maps::PairedProjectionTensorMaps;
use crate::row_grid_operand_tensor_maps::RowGridOperandTensorMaps;
use crate::split_output_linear_rows::SplitOutputLinearRows;
use crate::tensor_map_layout::TensorMapLayout;
use crate::unsplit_kernel_launch::UnsplitKernelLaunch;

macro_rules! with_loaded_kernel_families {
    ($device:expr, $loaded:expr, []) => {
        Ok($loaded)
    };
    ($device:expr, $loaded:expr, [$family:ident: $kernels:ty => $not_loaded:path $(, $rest:ident: $rest_kernels:ty => $rest_not_loaded:path)* $(,)?]) => {
        <$kernels>::load($device).map_err($not_loaded).and_then(|$family| {
            with_loaded_kernel_families!($device, $loaded, [$($rest: $rest_kernels => $rest_not_loaded),*])
        })
    };
}

#[derive(Debug)]
pub struct CudaKernels {
    activation_quantization: ActivationQuantizationKernels,
    device: CudaDevice,
    embedding_lookup: EmbeddingLookupKernels,
    gated_delta_rule: GatedDeltaRuleKernels,
    kernels: LoadedCudaKernelFamily<CudaKernel>,
    logit_argmax: LogitArgmaxKernels,
    normalization: NormalizationKernels,
    paged_attention: PagedAttentionKernels,
    quantization_calibration: QuantizationCalibrationKernels,
    routed_experts: RoutedExpertsKernels,
    swiglu: SwigluKernels,
}

impl CudaKernels {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a context that cannot be made current, of a resident thread capacity the device does not report, of a module the driver does not load or of a kernel function missing from it.
    pub fn load(device: CudaDevice) -> Result<Self, CudaKernelsError> {
        with_loaded_kernel_families!(
            &device,
            Self {
                activation_quantization,
                device,
                embedding_lookup,
                gated_delta_rule,
                kernels,
                logit_argmax,
                normalization,
                paged_attention,
                quantization_calibration,
                routed_experts,
                swiglu,
            },
            [
                kernels: LoadedCudaKernelFamily<CudaKernel> => CudaKernelsError::KernelsNotLoaded,
                activation_quantization: ActivationQuantizationKernels => CudaKernelsError::ActivationQuantizationKernelsNotLoaded,
                embedding_lookup: EmbeddingLookupKernels => CudaKernelsError::EmbeddingLookupKernelsNotLoaded,
                normalization: NormalizationKernels => CudaKernelsError::NormalizationKernelsNotLoaded,
                swiglu: SwigluKernels => CudaKernelsError::SwigluKernelsNotLoaded,
                logit_argmax: LogitArgmaxKernels => CudaKernelsError::LogitArgmaxKernelsNotLoaded,
                quantization_calibration: QuantizationCalibrationKernels => CudaKernelsError::QuantizationCalibrationKernelsNotLoaded,
                paged_attention: PagedAttentionKernels => CudaKernelsError::PagedAttentionKernelsNotLoaded,
                gated_delta_rule: GatedDeltaRuleKernels => CudaKernelsError::GatedDeltaRuleKernelsNotLoaded,
                routed_experts: RoutedExpertsKernels => CudaKernelsError::RoutedExpertsKernelsNotLoaded,
            ]
        )
    }

    #[must_use]
    pub const fn activation_quantization(&self) -> &ActivationQuantizationKernels {
        &self.activation_quantization
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a context that cannot be made current or of a queued kernel that did not complete.
    pub fn await_queued_kernels(&self) -> Result<(), CudaKernelsError> {
        self.device
            .make_current()
            .map_err(CudaKernelsError::ContextNotMadeCurrent)
            .and_then(|()| {
                self.device
                    .synchronize()
                    .map_err(|source| CudaKernelsError::QueuedKernelsNotCompleted { source })
            })
    }

    #[must_use]
    pub const fn cuda_toolkit_version() -> CudaVersion {
        include!(concat!(env!("OUT_DIR"), "/kernels_cuda_toolkit_version.rs"))
    }

    #[must_use]
    pub const fn device(&self) -> &CudaDevice {
        &self.device
    }

    #[must_use]
    pub const fn embedding_lookup(&self) -> &EmbeddingLookupKernels {
        &self.embedding_lookup
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its F32 rows, weight, F32 bias or F32 output, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn f32_affine_rows(&self, f32_affine_rows: AffineRows) -> Result<(), CudaKernelsError> {
        self.validate_then_launch_and_await(&UnsplitKernelLaunch::F32AffineRows(f32_affine_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its rows, F32 weight or F32 logits, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn f32_weight_logit_rows(
        &self,
        f32_weight_logit_rows: LinearRows,
    ) -> Result<(), CudaKernelsError> {
        self.validate_then_launch_and_await(&UnsplitKernelLaunch::F32WeightLogitRows(
            f32_weight_logit_rows,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns past the grid limit, of a buffer too small for its code rows, token scales, weight code rows, output channel scales or output rows, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn fp8_e4m3_linear_rows(
        &self,
        fp8_e4m3_linear_rows: Fp8E4m3LinearRows,
    ) -> Result<(), CudaKernelsError> {
        self.validate_then_launch_and_await(&UnsplitKernelLaunch::Fp8E4m3LinearRows(
            fp8_e4m3_linear_rows,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its code rows, scales, weight or output segments, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn fp8_e4m3_split_output_linear_rows(
        &self,
        fp8_e4m3_split_output_linear_rows: Fp8E4m3SplitOutputLinearRows,
    ) -> Result<(), CudaKernelsError> {
        self.validate_then_launch_and_await(&UnsplitKernelLaunch::Fp8E4m3SplitOutputLinearRows(
            fp8_e4m3_split_output_linear_rows,
        ))
    }

    #[must_use]
    pub const fn gated_delta_rule(&self) -> &GatedDeltaRuleKernels {
        &self.gated_delta_rule
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its rows or weight, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn linear_rows(&self, linear_rows: LinearRows) -> Result<(), CudaKernelsError> {
        self.validate_then_launch_and_await(&UnsplitKernelLaunch::LinearRows(linear_rows))
    }

    #[must_use]
    pub const fn logit_argmax(&self) -> &LogitArgmaxKernels {
        &self.logit_argmax
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its rows, weight or F32 logits, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn logit_rows(&self, logit_rows: LinearRows) -> Result<(), CudaKernelsError> {
        self.validate_then_launch_and_await(&UnsplitKernelLaunch::LogitRows(logit_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns past the grid limit, of a buffer too small for its rows, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn low_rank_updated_linear_rows(
        &self,
        low_rank_updated_linear_rows: LowRankUpdatedLinearRows,
    ) -> Result<(), CudaKernelsError> {
        self.validate_then_launch_and_await(&UnsplitKernelLaunch::LowRankUpdatedLinearRows(
            low_rank_updated_linear_rows,
        ))
    }

    #[must_use]
    pub const fn normalization(&self) -> &NormalizationKernels {
        &self.normalization
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of input columns that are not whole NVFP4 blocks, of output columns past the grid limit, of a buffer too small for its rows, packed weight rows, block scales or global scale, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn nvfp4_linear_rows(
        &self,
        nvfp4_linear_rows: Nvfp4LinearRows,
    ) -> Result<(), CudaKernelsError> {
        self.validate_then_launch_and_await(&UnsplitKernelLaunch::Nvfp4LinearRows(
            nvfp4_linear_rows,
        ))
    }

    #[must_use]
    pub const fn paged_attention(&self) -> &PagedAttentionKernels {
        &self.paged_attention
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns past the grid limit, of unaligned operands, of a buffer too small for its code rows, scales, weights, output segments or BF16 output rows, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn paired_fp8_e4m3_and_bf16_projections(
        &self,
        paired_fp8_e4m3_and_bf16_projections: PairedFp8E4m3AndBf16Projections,
    ) -> Result<(), CudaKernelsError> {
        self.validate_then_launch_and_await(&UnsplitKernelLaunch::PairedFp8E4m3AndBf16Projections(
            paired_fp8_e4m3_and_bf16_projections,
        ))
    }

    #[must_use]
    pub const fn quantization_calibration(&self) -> &QuantizationCalibrationKernels {
        &self.quantization_calibration
    }

    #[must_use]
    pub const fn routed_experts(&self) -> &RoutedExpertsKernels {
        &self.routed_experts
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows, weight or output segments, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn split_output_linear_rows(
        &self,
        split_output_linear_rows: SplitOutputLinearRows,
    ) -> Result<(), CudaKernelsError> {
        self.validate_then_launch_and_await(&UnsplitKernelLaunch::SplitOutputLinearRows(
            split_output_linear_rows,
        ))
    }

    #[must_use]
    pub const fn swiglu(&self) -> &SwigluKernels {
        &self.swiglu
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a context that cannot be made current or of a module the driver does not unload.
    pub fn unload(self) -> Result<CudaDevice, CudaKernelsError> {
        let Self {
            activation_quantization,
            device,
            embedding_lookup,
            gated_delta_rule,
            kernels,
            logit_argmax,
            normalization,
            paged_attention,
            quantization_calibration,
            routed_experts,
            swiglu,
            ..
        } = self;

        [
            kernels
                .unload(&device)
                .map_err(CudaKernelsError::KernelsNotUnloaded),
            activation_quantization
                .unload(&device)
                .map_err(CudaKernelsError::ActivationQuantizationKernelsNotUnloaded),
            embedding_lookup
                .unload(&device)
                .map_err(CudaKernelsError::EmbeddingLookupKernelsNotUnloaded),
            normalization
                .unload(&device)
                .map_err(CudaKernelsError::NormalizationKernelsNotUnloaded),
            swiglu
                .unload(&device)
                .map_err(CudaKernelsError::SwigluKernelsNotUnloaded),
            logit_argmax
                .unload(&device)
                .map_err(CudaKernelsError::LogitArgmaxKernelsNotUnloaded),
            quantization_calibration
                .unload(&device)
                .map_err(CudaKernelsError::QuantizationCalibrationKernelsNotUnloaded),
            paged_attention
                .unload(&device)
                .map_err(CudaKernelsError::PagedAttentionKernelsNotUnloaded),
            gated_delta_rule
                .unload(&device)
                .map_err(CudaKernelsError::GatedDeltaRuleKernelsNotUnloaded),
            routed_experts
                .unload(&device)
                .map_err(CudaKernelsError::RoutedExpertsKernelsNotUnloaded),
        ]
        .into_iter()
        .fold(Ok(()), Result::and)
        .map(|()| device)
    }

    pub(crate) fn await_kernel(&self, kernel: CudaKernel) -> Result<(), CudaKernelsError> {
        self.device
            .make_current()
            .map_err(CudaKernelsError::ContextNotMadeCurrent)
            .and_then(|()| {
                self.device
                    .synchronize()
                    .map_err(|source| CudaKernelsError::KernelNotCompleted { kernel, source })
            })
    }

    pub(crate) fn launch_f32_affine_rows(
        &self,
        AffineRows {
            projection:
                LinearRows {
                    input_rows,
                    weight,
                    row_count,
                    input_column_count,
                    output_column_count,
                    output_rows,
                },
            bias,
        }: AffineRows,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut bias_pointer = bias.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut bias_pointer).cast(),
                (&raw mut input_column_count_argument).cast(),
                (&raw mut output_column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut output_rows_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_f32_weight_logit_rows(
        &self,
        f32_weight_logit_rows: LinearRows,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        self.launch_projection(f32_weight_logit_rows, planned)
    }

    pub(crate) fn launch_fp8_e4m3_linear_rows(
        &self,
        Fp8E4m3LinearRows {
            input_rows:
                Fp8E4m3ActivationRowsAndRowScales {
                    code_rows: input_code_rows,
                    row_scales,
                },
            weight:
                Fp8E4m3Weight {
                    code_rows: weight_code_rows,
                    output_channel_scales,
                },
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        }: Fp8E4m3LinearRows,
        &tensor_maps: &RowGridOperandTensorMaps,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        let mut input_code_rows_pointer = input_code_rows.device_pointer;
        let mut row_scales_pointer = row_scales.device_pointer;
        let mut weight_code_rows_pointer = weight_code_rows.device_pointer;
        let mut output_channel_scales_pointer = output_channel_scales.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        if planned.kernel == CudaKernel::Fp8E4m3LinearMmaRowGridTilesStagedByTma {
            let mut tensor_maps_argument = tensor_maps;

            self.launch(
                planned,
                &mut [
                    (&raw mut tensor_maps_argument).cast(),
                    (&raw mut row_scales_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_rows_pointer).cast(),
                ],
            )
        } else {
            self.launch(
                planned,
                &mut [
                    (&raw mut input_code_rows_pointer).cast(),
                    (&raw mut row_scales_pointer).cast(),
                    (&raw mut weight_code_rows_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_rows_pointer).cast(),
                ],
            )
        }
    }

    pub(crate) fn launch_fp8_e4m3_split_output_linear_rows(
        &self,
        Fp8E4m3SplitOutputLinearRows {
            input_rows:
                Fp8E4m3ActivationRowsAndRowScales {
                    code_rows: input_code_rows,
                    row_scales,
                },
            weight:
                Fp8E4m3Weight {
                    code_rows: weight_code_rows,
                    output_channel_scales,
                },
            row_count,
            input_column_count,
            output_segments,
        }: Fp8E4m3SplitOutputLinearRows,
        &tensor_maps: &RowGridOperandTensorMaps,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        let mut input_code_rows_pointer = input_code_rows.device_pointer;
        let mut row_scales_pointer = row_scales.device_pointer;
        let mut weight_code_rows_pointer = weight_code_rows.device_pointer;
        let mut output_channel_scales_pointer = output_channel_scales.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_segments.output_column_count().get();
        let mut row_count_argument = row_count.get();
        let mut output_segments_argument = output_segments.kernel_parameter();

        if planned.kernel == CudaKernel::Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma {
            let mut tensor_maps_argument = tensor_maps;

            self.launch(
                planned,
                &mut [
                    (&raw mut tensor_maps_argument).cast(),
                    (&raw mut row_scales_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_segments_argument).cast(),
                ],
            )
        } else {
            self.launch(
                planned,
                &mut [
                    (&raw mut input_code_rows_pointer).cast(),
                    (&raw mut row_scales_pointer).cast(),
                    (&raw mut weight_code_rows_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_segments_argument).cast(),
                ],
            )
        }
    }

    pub(crate) fn launch_kernel(
        &self,
        launch: &UnsplitKernelLaunch,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        match *launch {
            UnsplitKernelLaunch::F32AffineRows(arguments) => {
                self.launch_f32_affine_rows(arguments, planned)
            }
            UnsplitKernelLaunch::F32WeightLogitRows(arguments) => {
                self.launch_f32_weight_logit_rows(arguments, planned)
            }
            UnsplitKernelLaunch::PairedFp8E4m3AndBf16Projections(arguments) => self
                .launch_paired_fp8_e4m3_and_bf16_projections_encoding_tensor_maps(
                    arguments, planned,
                ),
            UnsplitKernelLaunch::Fp8E4m3LinearRows(arguments) => {
                self.launch_fp8_e4m3_linear_rows_encoding_tensor_maps(arguments, planned)
            }
            UnsplitKernelLaunch::Fp8E4m3SplitOutputLinearRows(arguments) => self
                .launch_fp8_e4m3_split_output_linear_rows_encoding_tensor_maps(arguments, planned),
            UnsplitKernelLaunch::LinearRows(arguments) => {
                self.launch_linear_rows_encoding_tensor_maps(arguments, planned)
            }
            UnsplitKernelLaunch::LogitRows(arguments) => self.launch_projection(arguments, planned),
            UnsplitKernelLaunch::LowRankUpdatedLinearRows(arguments) => {
                self.launch_low_rank_updated_linear_rows(arguments, planned)
            }
            UnsplitKernelLaunch::Nvfp4LinearRows(arguments) => {
                self.launch_nvfp4_linear_rows_encoding_tensor_maps(arguments, planned)
            }
            UnsplitKernelLaunch::SplitOutputLinearRows(arguments) => {
                self.launch_split_output_linear_rows_encoding_tensor_maps(arguments, planned)
            }
        }
    }

    pub(crate) fn launch_linear_rows(
        &self,
        arguments: LinearRows,
        tensor_maps: Option<&RowGridOperandTensorMaps>,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        if planned.kernel == CudaKernel::LinearMmaLargeRowGridTilesStagedByTma {
            let LinearRows {
                input_column_count,
                output_column_count,
                row_count,
                output_rows,
                ..
            } = arguments;
            let mut input_column_count_argument = input_column_count.get();
            let mut output_column_count_argument = output_column_count.get();
            let mut row_count_argument = row_count.get();
            let mut output_rows_pointer = output_rows.device_pointer;

            tensor_maps
                .copied()
                .ok_or(CudaKernelsError::LinearRowsTensorMapsAbsent)
                .and_then(|mut tensor_maps_argument| {
                    self.launch(
                        planned,
                        &mut [
                            (&raw mut tensor_maps_argument).cast(),
                            (&raw mut input_column_count_argument).cast(),
                            (&raw mut output_column_count_argument).cast(),
                            (&raw mut row_count_argument).cast(),
                            (&raw mut output_rows_pointer).cast(),
                        ],
                    )
                })
        } else {
            self.launch_projection(arguments, planned)
        }
    }

    pub(crate) fn launch_low_rank_updated_linear_rows(
        &self,
        LowRankUpdatedLinearRows {
            linear_rows:
                LinearRows {
                    input_rows,
                    weight,
                    row_count,
                    input_column_count,
                    output_column_count,
                    output_rows,
                },
            low_rank_rows,
            up_weight,
            rank,
            scale,
        }: LowRankUpdatedLinearRows,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut low_rank_rows_pointer = low_rank_rows.device_pointer;
        let mut up_weight_pointer = up_weight.device_pointer;
        let mut scale_argument = scale;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut rank_argument = rank.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut low_rank_rows_pointer).cast(),
                (&raw mut up_weight_pointer).cast(),
                (&raw mut scale_argument).cast(),
                (&raw mut input_column_count_argument).cast(),
                (&raw mut output_column_count_argument).cast(),
                (&raw mut rank_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut output_rows_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_nvfp4_linear_rows(
        &self,
        Nvfp4LinearRows {
            input_rows:
                Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows,
                    block_scale_rows: input_block_scale_rows,
                },
            weight:
                Nvfp4Weight {
                    packed_rows,
                    block_scale_rows,
                },
            accumulator_scales,
            output_columns_per_accumulator_scale,
            row_count,
            input_row_bytes,
            output_column_count,
            output_rows,
        }: Nvfp4LinearRows,
        tensor_maps: Option<&Nvfp4LinearTensorMaps>,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        let input_column_count = input_row_bytes.columns();

        let mut packed_input_rows_pointer = packed_code_rows.device_pointer;
        let mut input_block_scale_rows_pointer = input_block_scale_rows.device_pointer;
        let mut packed_rows_pointer = packed_rows.device_pointer;
        let mut block_scale_rows_pointer = block_scale_rows.device_pointer;
        let mut accumulator_scales_pointer = accumulator_scales.device_pointer;
        let mut output_columns_per_accumulator_scale_argument =
            output_columns_per_accumulator_scale.get();
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        if planned.kernel == CudaKernel::Nvfp4LinearMmaRowGridTilesStagedByTma {
            tensor_maps
                .copied()
                .ok_or(CudaKernelsError::Nvfp4LinearTensorMapsAbsent)
                .and_then(
                    |Nvfp4LinearTensorMaps {
                         input: mut input_maps,
                         weight: mut weight_maps,
                     }| {
                        self.launch(
                            planned,
                            &mut [
                                (&raw mut input_maps).cast(),
                                (&raw mut weight_maps).cast(),
                                (&raw mut accumulator_scales_pointer).cast(),
                                (&raw mut output_columns_per_accumulator_scale_argument).cast(),
                                (&raw mut input_column_count_argument).cast(),
                                (&raw mut output_column_count_argument).cast(),
                                (&raw mut row_count_argument).cast(),
                                (&raw mut output_rows_pointer).cast(),
                            ],
                        )
                    },
                )
        } else {
            self.launch(
                planned,
                &mut [
                    (&raw mut packed_input_rows_pointer).cast(),
                    (&raw mut input_block_scale_rows_pointer).cast(),
                    (&raw mut packed_rows_pointer).cast(),
                    (&raw mut block_scale_rows_pointer).cast(),
                    (&raw mut accumulator_scales_pointer).cast(),
                    (&raw mut output_columns_per_accumulator_scale_argument).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_rows_pointer).cast(),
                ],
            )
        }
    }

    pub(crate) fn launch_paired_fp8_e4m3_and_bf16_projections(
        &self,
        PairedFp8E4m3AndBf16Projections {
            fp8_e4m3:
                Fp8E4m3SplitOutputLinearRows {
                    input_rows:
                        Fp8E4m3ActivationRowsAndRowScales {
                            code_rows: input_code_rows,
                            row_scales,
                        },
                    weight:
                        Fp8E4m3Weight {
                            code_rows: weight_code_rows,
                            output_channel_scales,
                        },
                    row_count,
                    input_column_count,
                    output_segments,
                },
            bf16:
                PairedBf16Projection {
                    input_rows: bf16_input_rows,
                    weight: bf16_weight,
                    output_column_count: bf16_output_column_count,
                    output_rows: bf16_output_rows,
                },
        }: PairedFp8E4m3AndBf16Projections,
        &PairedProjectionTensorMaps { fp8_e4m3, bf16 }: &PairedProjectionTensorMaps,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        let mut input_code_rows_pointer = input_code_rows.device_pointer;
        let mut row_scales_pointer = row_scales.device_pointer;
        let mut weight_code_rows_pointer = weight_code_rows.device_pointer;
        let mut output_channel_scales_pointer = output_channel_scales.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_segments.output_column_count().get();
        let mut row_count_argument = row_count.get();
        let mut output_segments_argument = output_segments.kernel_parameter();
        let mut bf16_input_rows_pointer = bf16_input_rows.device_pointer;
        let mut bf16_weight_pointer = bf16_weight.device_pointer;
        let mut bf16_output_column_count_argument = bf16_output_column_count.get();
        let mut bf16_output_rows_pointer = bf16_output_rows.device_pointer;

        if planned.kernel == CudaKernel::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma {
            let mut fp8_e4m3_tensor_maps_argument = fp8_e4m3;
            let mut bf16_tensor_maps_argument = bf16;

            self.launch(
                planned,
                &mut [
                    (&raw mut fp8_e4m3_tensor_maps_argument).cast(),
                    (&raw mut row_scales_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_segments_argument).cast(),
                    (&raw mut bf16_output_column_count_argument).cast(),
                    (&raw mut bf16_tensor_maps_argument).cast(),
                    (&raw mut bf16_output_rows_pointer).cast(),
                ],
            )
        } else {
            self.launch(
                planned,
                &mut [
                    (&raw mut input_code_rows_pointer).cast(),
                    (&raw mut row_scales_pointer).cast(),
                    (&raw mut weight_code_rows_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_segments_argument).cast(),
                    (&raw mut bf16_input_rows_pointer).cast(),
                    (&raw mut bf16_weight_pointer).cast(),
                    (&raw mut bf16_output_column_count_argument).cast(),
                    (&raw mut bf16_output_rows_pointer).cast(),
                ],
            )
        }
    }

    pub(crate) fn launch_projection(
        &self,
        LinearRows {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        }: LinearRows,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut input_column_count_argument).cast(),
                (&raw mut output_column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut output_rows_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_split_output_linear_rows(
        &self,
        SplitOutputLinearRows {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_segments,
        }: SplitOutputLinearRows,
        tensor_maps: Option<&RowGridOperandTensorMaps>,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_segments.output_column_count().get();
        let mut row_count_argument = row_count.get();
        let mut output_segments_argument = output_segments.kernel_parameter();

        if planned.kernel == CudaKernel::SplitOutputLinearMmaLargeRowGridTilesStagedByTma {
            return tensor_maps
                .copied()
                .ok_or(CudaKernelsError::SplitOutputLinearRowsTensorMapsAbsent)
                .and_then(|mut tensor_maps_argument| {
                    self.launch(
                        planned,
                        &mut [
                            (&raw mut tensor_maps_argument).cast(),
                            (&raw mut input_column_count_argument).cast(),
                            (&raw mut output_column_count_argument).cast(),
                            (&raw mut row_count_argument).cast(),
                            (&raw mut output_segments_argument).cast(),
                        ],
                    )
                });
        }

        self.launch(
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut input_column_count_argument).cast(),
                (&raw mut output_column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut output_segments_argument).cast(),
            ],
        )
    }

    fn launch(
        &self,
        planned: PlannedKernelLaunch<CudaKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), CudaKernelsError> {
        self.kernels
            .launch(&self.device, planned, kernel_parameters)
            .map_err(CudaKernelsError::KernelNotLaunched)
    }

    fn launch_fp8_e4m3_linear_rows_encoding_tensor_maps(
        &self,
        arguments: Fp8E4m3LinearRows,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        arguments
            .tensor_maps(TensorMapLayout::encoded)
            .and_then(|tensor_maps| {
                self.launch_fp8_e4m3_linear_rows(arguments, &tensor_maps, planned)
            })
    }

    fn launch_fp8_e4m3_split_output_linear_rows_encoding_tensor_maps(
        &self,
        arguments: Fp8E4m3SplitOutputLinearRows,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        arguments
            .tensor_maps(TensorMapLayout::encoded)
            .and_then(|tensor_maps| {
                self.launch_fp8_e4m3_split_output_linear_rows(arguments, &tensor_maps, planned)
            })
    }

    fn launch_linear_rows_encoding_tensor_maps(
        &self,
        arguments: LinearRows,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        arguments
            .tensor_maps_if_wide_enough_for_large_calls(TensorMapLayout::encoded)
            .and_then(|tensor_maps| {
                self.launch_linear_rows(arguments, tensor_maps.as_ref(), planned)
            })
    }

    fn launch_nvfp4_linear_rows_encoding_tensor_maps(
        &self,
        arguments: Nvfp4LinearRows,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        arguments
            .tensor_maps(TensorMapLayout::encoded)
            .and_then(|tensor_maps| {
                self.launch_nvfp4_linear_rows(arguments, tensor_maps.as_ref(), planned)
            })
    }

    fn launch_paired_fp8_e4m3_and_bf16_projections_encoding_tensor_maps(
        &self,
        arguments: PairedFp8E4m3AndBf16Projections,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        arguments
            .tensor_maps(TensorMapLayout::encoded)
            .and_then(|tensor_maps| {
                self.launch_paired_fp8_e4m3_and_bf16_projections(arguments, &tensor_maps, planned)
            })
    }

    fn launch_split_output_linear_rows_encoding_tensor_maps(
        &self,
        arguments: SplitOutputLinearRows,
        planned: PlannedKernelLaunch<CudaKernel>,
    ) -> Result<(), CudaKernelsError> {
        arguments
            .tensor_maps_if_wide_enough_for_large_calls(TensorMapLayout::encoded)
            .and_then(|tensor_maps| {
                self.launch_split_output_linear_rows(arguments, tensor_maps.as_ref(), planned)
            })
    }

    fn validate_then_launch_and_await(
        &self,
        launch: &UnsplitKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let fixed_shape = launch.fixed_launch_shape();
        let planned = launch.planned_launch(fixed_shape);

        launch
            .validate(fixed_shape)
            .and_then(|()| self.launch_kernel(launch, planned))
            .and_then(|()| self.await_kernel(planned.kernel))
    }
}
