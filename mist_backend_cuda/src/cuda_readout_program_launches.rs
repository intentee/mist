use std::num::NonZeroUsize;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernels::affine_rows::AffineRows;
use mist_cuda_kernels::kernel_launch::KernelLaunch;
use mist_cuda_kernels::kernel_launch_list::KernelLaunchList;
use mist_cuda_kernels::kernel_launch_list_builder::KernelLaunchListBuilder;
use mist_cuda_kernels::layer_norm_rows::LayerNormRows;
use mist_cuda_kernels::linear_rows::LinearRows;
use mist_cuda_kernels::readout_program_count_expression::ReadoutProgramCountExpression;
use mist_cuda_kernels::readout_program_counts::ReadoutProgramCounts;
use mist_cuda_memory_layout::cuda_readout_operation_regions::CudaReadoutOperationRegions;
use mist_cuda_memory_layout::cuda_readout_program_regions::CudaReadoutProgramRegions;
use mist_cuda_memory_layout::cuda_readout_step_regions::CudaReadoutStepRegions;
use mist_readout_program::readout_plane::ReadoutPlane;
use mist_readout_program::readout_plane_disposition::ReadoutPlaneDisposition;

use crate::cuda_backend_error::CudaBackendError;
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
    pub fn of_regions(
        CudaReadoutProgramRegions {
            final_hidden_state_rows,
            steps,
            chunk_row_capacity,
            returned_width,
        }: &CudaReadoutProgramRegions,
    ) -> Result<Self, CudaBackendError> {
        steps
            .iter()
            .enumerate()
            .try_fold(
                KernelLaunchListBuilder::new(ReadoutProgramCounts {
                    chunk_rows: *chunk_row_capacity,
                }),
                |mut launch_list_builder, (step_index, step)| {
                    Self::plane_rows(*final_hidden_state_rows, steps, step_index, step.input)
                        .and_then(|input_rows| Self::kernel_launch(step_index, step, input_rows))
                        .and_then(|kernel_launch| {
                            launch_list_builder
                                .push(kernel_launch)
                                .map_err(CudaBackendError::KernelLaunchInvalidAtStepCapacity)
                        })
                        .map(|()| launch_list_builder)
                },
            )
            .and_then(|launch_list_builder| {
                steps
                    .iter()
                    .filter(
                        |CudaReadoutStepRegions {
                             output_disposition, ..
                         }| {
                            *output_disposition == ReadoutPlaneDisposition::Returned
                        },
                    )
                    .map(
                        |CudaReadoutStepRegions {
                             output_rows,
                             output_width,
                             ..
                         }| {
                            usize::try_from(output_width.get())
                                .map(|width| CudaReturnedReadoutPlane {
                                    rows: *output_rows,
                                    width,
                                })
                                .map_err(CudaBackendError::ReadoutPlaneWidthExceedsUsize)
                        },
                    )
                    .collect::<Result<Vec<CudaReturnedReadoutPlane>, CudaBackendError>>()
                    .and_then(|returned_planes| {
                        NonZeroUsize::try_from(*chunk_row_capacity)
                            .map_err(CudaBackendError::ReadoutChunkRowCapacityExceedsUsize)
                            .and_then(|chunk_row_capacity| {
                                usize::try_from(returned_width.get())
                                    .map_err(CudaBackendError::ReadoutReturnedWidthExceedsUsize)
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
        step_index: usize,
        &CudaReadoutStepRegions {
            input_width,
            operation,
            output_rows,
            output_width,
            ..
        }: &CudaReadoutStepRegions,
        input_rows: CudaReadoutPlaneRows,
    ) -> Result<KernelLaunch<ReadoutProgramCountExpression>, CudaBackendError> {
        match operation {
            CudaReadoutOperationRegions::Affine { weight, bias } => match input_rows {
                CudaReadoutPlaneRows::F32(input_rows) => {
                    Ok(KernelLaunch::F32AffineRows(AffineRows {
                        projection: LinearRows {
                            input_rows,
                            weight,
                            row_count: ReadoutProgramCountExpression::ChunkRows,
                            input_column_count: input_width,
                            output_column_count: output_width,
                            output_rows,
                        },
                        bias,
                    }))
                }
                CudaReadoutPlaneRows::Bf16(_) => {
                    Err(CudaBackendError::ReadoutAffineOfFinalHiddenStateUnsupported { step_index })
                }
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
                    CudaReadoutPlaneRows::Bf16(input_rows) => {
                        KernelLaunch::LayerNormRows(layer_norm_rows(input_rows))
                    }
                    CudaReadoutPlaneRows::F32(input_rows) => {
                        KernelLaunch::F32LayerNormRows(layer_norm_rows(input_rows))
                    }
                })
            }
        }
    }

    fn plane_rows(
        final_hidden_state_rows: CudaDeviceRegion,
        steps: &[CudaReadoutStepRegions],
        step_index: usize,
        plane: ReadoutPlane,
    ) -> Result<CudaReadoutPlaneRows, CudaBackendError> {
        match plane {
            ReadoutPlane::FinalHiddenStates => {
                Ok(CudaReadoutPlaneRows::Bf16(final_hidden_state_rows))
            }
            ReadoutPlane::StepOutput {
                step_index: read_step_index,
            } => steps
                .get(read_step_index)
                .map(|CudaReadoutStepRegions { output_rows, .. }| {
                    CudaReadoutPlaneRows::F32(*output_rows)
                })
                .ok_or(CudaBackendError::ReadoutStepReadsUnwrittenPlane {
                    step_index,
                    read_step_index,
                }),
        }
    }
}
