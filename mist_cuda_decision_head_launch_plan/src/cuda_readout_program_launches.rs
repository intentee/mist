use std::num::NonZeroUsize;

use mist_batch_dimension_expressions::readout_program_count_expression::ReadoutProgramCountExpression;
use mist_batch_dimension_expressions::readout_program_counts::ReadoutProgramCounts;
use mist_cuda_arena_layout::cuda_readout_instruction_regions::CudaReadoutInstructionRegions;
use mist_cuda_arena_layout::cuda_readout_operation_regions::CudaReadoutOperationRegions;
use mist_cuda_arena_layout::cuda_readout_program_regions::CudaReadoutProgramRegions;
use mist_cuda_dense_projection_kernels::affine_rows::AffineRows;
use mist_cuda_dense_projection_kernels::dense_projection_launch::DenseProjectionLaunch;
use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernels::kernel_launch::KernelLaunch;
use mist_cuda_kernels::kernel_launch_list::KernelLaunchList;
use mist_cuda_kernels::kernel_launch_list_builder::KernelLaunchListBuilder;
use mist_cuda_normalization_kernels::layer_norm_rows::LayerNormRows;
use mist_cuda_normalization_kernels::normalization_launch::NormalizationLaunch;
use mist_decision_head_program_ir::readout_plane::ReadoutPlane;
use mist_decision_head_program_ir::readout_plane_disposition::ReadoutPlaneDisposition;

use crate::cuda_hidden_state_readout_launches_error::CudaHiddenStateReadoutLaunchesError;
use crate::cuda_readout_plane_rows::CudaReadoutPlaneRows;
use crate::cuda_returned_readout_plane::CudaReturnedReadoutPlane;

#[derive(Clone, Debug)]
pub struct CudaReadoutProgramLaunches {
    pub kernel_launch_list: KernelLaunchList<ReadoutProgramCountExpression>,
    pub final_hidden_state_rows: CudaDeviceRegion,
    pub returned_planes: Vec<CudaReturnedReadoutPlane>,
    pub returned_width: usize,
    pub chunk_row_capacity: NonZeroUsize,
}

impl CudaReadoutProgramLaunches {
    /// # Errors
    ///
    /// Returns the [`CudaHiddenStateReadoutLaunchesError`] of an instruction that projects the final hidden states or reads a plane the program does not hold, of an invalid launch, or of a width or row capacity past usize.
    pub fn of_regions(
        CudaReadoutProgramRegions {
            final_hidden_state_rows,
            instructions,
            chunk_row_capacity,
            returned_width,
        }: &CudaReadoutProgramRegions,
    ) -> Result<Self, CudaHiddenStateReadoutLaunchesError> {
        instructions
            .iter()
            .enumerate()
            .try_fold(
                KernelLaunchListBuilder::new(ReadoutProgramCounts {
                    chunk_rows: *chunk_row_capacity,
                }),
                |mut launch_list_builder, (instruction_index, instruction)| {
                    Self::plane_rows(
                        *final_hidden_state_rows,
                        instructions,
                        instruction_index,
                        instruction.input,
                    )
                    .and_then(|input_rows| {
                        Self::kernel_launch(instruction_index, instruction, input_rows)
                    })
                    .and_then(|kernel_launch| {
                        launch_list_builder
                            .push(kernel_launch)
                            .map_err(CudaHiddenStateReadoutLaunchesError::ProgramLaunchInvalid)
                    })
                    .map(|()| launch_list_builder)
                },
            )
            .and_then(|launch_list_builder| {
                instructions
                    .iter()
                    .filter(
                        |CudaReadoutInstructionRegions {
                             output_disposition, ..
                         }| {
                            *output_disposition == ReadoutPlaneDisposition::Returned
                        },
                    )
                    .map(
                        |CudaReadoutInstructionRegions {
                             output_rows,
                             output_width,
                             ..
                         }| {
                            usize::try_from(output_width.get())
                                .map(|width| CudaReturnedReadoutPlane {
                                    rows: *output_rows,
                                    width,
                                })
                                .map_err(CudaHiddenStateReadoutLaunchesError::ReturnedPlaneWidthExceedsUsize)
                        },
                    )
                    .collect::<Result<Vec<CudaReturnedReadoutPlane>, CudaHiddenStateReadoutLaunchesError>>()
                    .and_then(|returned_planes| {
                        NonZeroUsize::try_from(*chunk_row_capacity)
                            .map_err(CudaHiddenStateReadoutLaunchesError::ChunkRowCapacityExceedsUsize)
                            .and_then(|chunk_row_capacity| {
                                usize::try_from(returned_width.get())
                                    .map_err(CudaHiddenStateReadoutLaunchesError::ReturnedWidthExceedsUsize)
                                    .map(|returned_width| Self {
                                        kernel_launch_list: launch_list_builder.finish(),
                                        final_hidden_state_rows: *final_hidden_state_rows,
                                        returned_planes,
                                        returned_width,
                                        chunk_row_capacity,
                                    })
                            })
                    })
            })
    }

    fn kernel_launch(
        instruction_index: usize,
        &CudaReadoutInstructionRegions {
            input_width,
            operation,
            output_rows,
            output_width,
            ..
        }: &CudaReadoutInstructionRegions,
        input_rows: CudaReadoutPlaneRows,
    ) -> Result<KernelLaunch<ReadoutProgramCountExpression>, CudaHiddenStateReadoutLaunchesError>
    {
        match operation {
            CudaReadoutOperationRegions::Affine { weight, bias } => match input_rows {
                CudaReadoutPlaneRows::F32(input_rows) => Ok(KernelLaunch::DenseProjection(
                    Box::new(DenseProjectionLaunch::F32AffineRows(AffineRows {
                        projection: LinearRows {
                            input_rows,
                            weight,
                            row_count: ReadoutProgramCountExpression::ChunkRows,
                            input_column_count: input_width,
                            output_column_count: output_width,
                            output_rows,
                        },
                        bias,
                    })),
                )),
                CudaReadoutPlaneRows::Bf16(_) => Err(
                    CudaHiddenStateReadoutLaunchesError::AffineOfFinalHiddenStateUnsupported {
                        instruction_index,
                    },
                ),
            },
            CudaReadoutOperationRegions::LayerNorm {
                weight,
                bias,
                epsilon,
            } => {
                let layer_norm_rows = |input_rows| LayerNormRows {
                    input_rows,
                    weight,
                    bias,
                    epsilon,
                    row_count: ReadoutProgramCountExpression::ChunkRows,
                    column_count: input_width,
                    output_rows,
                };

                Ok(match input_rows {
                    CudaReadoutPlaneRows::Bf16(input_rows) => KernelLaunch::Normalization(
                        NormalizationLaunch::LayerNorm(layer_norm_rows(input_rows)),
                    ),
                    CudaReadoutPlaneRows::F32(input_rows) => KernelLaunch::Normalization(
                        NormalizationLaunch::F32LayerNorm(layer_norm_rows(input_rows)),
                    ),
                })
            }
        }
    }

    fn plane_rows(
        final_hidden_state_rows: CudaDeviceRegion,
        instructions: &[CudaReadoutInstructionRegions],
        instruction_index: usize,
        plane: ReadoutPlane,
    ) -> Result<CudaReadoutPlaneRows, CudaHiddenStateReadoutLaunchesError> {
        match plane {
            ReadoutPlane::FinalHiddenStates => {
                Ok(CudaReadoutPlaneRows::Bf16(final_hidden_state_rows))
            }
            ReadoutPlane::InstructionOutput {
                instruction_index: read_instruction_index,
            } => instructions
                .get(..instruction_index)
                .and_then(|earlier_instructions| earlier_instructions.get(read_instruction_index))
                .map(|CudaReadoutInstructionRegions { output_rows, .. }| {
                    CudaReadoutPlaneRows::F32(*output_rows)
                })
                .ok_or(
                    CudaHiddenStateReadoutLaunchesError::InstructionReadsUnwrittenPlane {
                        instruction_index,
                        read_instruction_index,
                    },
                ),
        }
    }
}
