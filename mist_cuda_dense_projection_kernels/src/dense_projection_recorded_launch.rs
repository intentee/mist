use mist_batch_dimension_expressions::count_expression::CountExpression;

use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::dense_projection_launch::DenseProjectionLaunch;
use crate::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use crate::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use crate::linear_rows::LinearRows;
use crate::nvfp4_linear_rows::Nvfp4LinearRows;
use crate::nvfp4_linear_tensor_maps::Nvfp4LinearTensorMaps;
use crate::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use crate::paired_projection_tensor_maps::PairedProjectionTensorMaps;
use crate::row_grid_operand_tensor_maps::RowGridOperandTensorMaps;
use crate::split_output_linear_rows::SplitOutputLinearRows;
use crate::tensor_map_cache::TensorMapCache;

#[derive(Clone, Debug)]
pub enum DenseProjectionRecordedLaunch<TCountExpression: CountExpression> {
    Fp8E4m3LinearRows {
        arguments: Box<Fp8E4m3LinearRows<TCountExpression>>,
        tensor_maps: Box<RowGridOperandTensorMaps>,
    },
    Fp8E4m3SplitOutputLinearRows {
        arguments: Box<Fp8E4m3SplitOutputLinearRows<TCountExpression>>,
        tensor_maps: Box<RowGridOperandTensorMaps>,
    },
    LinearRows {
        arguments: Box<LinearRows<TCountExpression>>,
        tensor_maps: Option<Box<RowGridOperandTensorMaps>>,
    },
    Nvfp4LinearRows {
        arguments: Box<Nvfp4LinearRows<TCountExpression>>,
        tensor_maps: Option<Box<Nvfp4LinearTensorMaps>>,
    },
    PairedFp8E4m3AndBf16Projections {
        arguments: Box<PairedFp8E4m3AndBf16Projections<TCountExpression>>,
        tensor_maps: Box<PairedProjectionTensorMaps>,
    },
    SplitOutputLinearRows {
        arguments: Box<SplitOutputLinearRows<TCountExpression>>,
        tensor_maps: Option<Box<RowGridOperandTensorMaps>>,
    },
    WithoutTensorMaps(Box<DenseProjectionLaunch<TCountExpression>>),
}

impl<TCountExpression: CountExpression> DenseProjectionRecordedLaunch<TCountExpression> {
    /// Records `launch` with the tensor maps of its operands at the step capacity, `at_step_capacity`, taking each map from `tensor_map_cache`, which encodes a layout it does not hold yet.
    ///
    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of a tensor map that cannot be encoded or whose region does not fit 64 bits.
    pub fn recorded(
        launch: DenseProjectionLaunch<TCountExpression>,
        at_step_capacity: &DenseProjectionLaunch,
        tensor_map_cache: &mut TensorMapCache,
    ) -> Result<Self, DenseProjectionKernelsError> {
        match (launch, at_step_capacity) {
            (
                DenseProjectionLaunch::LinearRows(arguments),
                DenseProjectionLaunch::LinearRows(resolved_arguments),
            ) => resolved_arguments
                .tensor_maps_if_wide_enough_for_large_calls(|layout| {
                    tensor_map_cache.tensor_map(layout)
                })
                .map(|tensor_maps| Self::LinearRows {
                    arguments: Box::new(arguments),
                    tensor_maps: tensor_maps.map(Box::new),
                }),
            (
                DenseProjectionLaunch::SplitOutputLinearRows(arguments),
                DenseProjectionLaunch::SplitOutputLinearRows(resolved_arguments),
            ) => resolved_arguments
                .tensor_maps_if_wide_enough_for_large_calls(|layout| {
                    tensor_map_cache.tensor_map(layout)
                })
                .map(|tensor_maps| Self::SplitOutputLinearRows {
                    arguments: Box::new(arguments),
                    tensor_maps: tensor_maps.map(Box::new),
                }),
            (
                DenseProjectionLaunch::Nvfp4LinearRows(arguments),
                DenseProjectionLaunch::Nvfp4LinearRows(resolved_arguments),
            ) => resolved_arguments
                .tensor_maps(|layout| tensor_map_cache.tensor_map(layout))
                .map(|tensor_maps| Self::Nvfp4LinearRows {
                    arguments: Box::new(arguments),
                    tensor_maps: tensor_maps.map(Box::new),
                }),
            (
                DenseProjectionLaunch::Fp8E4m3LinearRows(arguments),
                DenseProjectionLaunch::Fp8E4m3LinearRows(resolved_arguments),
            ) => resolved_arguments
                .tensor_maps(|layout| tensor_map_cache.tensor_map(layout))
                .map(|tensor_maps| Self::Fp8E4m3LinearRows {
                    arguments: Box::new(arguments),
                    tensor_maps: Box::new(tensor_maps),
                }),
            (
                DenseProjectionLaunch::Fp8E4m3SplitOutputLinearRows(arguments),
                DenseProjectionLaunch::Fp8E4m3SplitOutputLinearRows(resolved_arguments),
            ) => resolved_arguments
                .tensor_maps(|layout| tensor_map_cache.tensor_map(layout))
                .map(|tensor_maps| Self::Fp8E4m3SplitOutputLinearRows {
                    arguments: Box::new(arguments),
                    tensor_maps: Box::new(tensor_maps),
                }),
            (
                DenseProjectionLaunch::PairedFp8E4m3AndBf16Projections(arguments),
                DenseProjectionLaunch::PairedFp8E4m3AndBf16Projections(resolved_arguments),
            ) => resolved_arguments
                .tensor_maps(|layout| tensor_map_cache.tensor_map(layout))
                .map(|tensor_maps| Self::PairedFp8E4m3AndBf16Projections {
                    arguments: Box::new(arguments),
                    tensor_maps: Box::new(tensor_maps),
                }),
            (launch, _) => Ok(Self::WithoutTensorMaps(Box::new(launch))),
        }
    }
}
