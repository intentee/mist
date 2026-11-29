use std::num::NonZeroU32;

use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::expert_routing::ExpertRouting;
use mist_cuda_kernels::group_expert_assignments::GroupExpertAssignments;
use mist_cuda_kernels::nvfp4_expert_linear_rows::Nvfp4ExpertLinearRows;
use mist_cuda_kernels::nvfp4_expert_weights::Nvfp4ExpertWeights;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_nvfp4_reference::nvfp4_rows::Nvfp4Rows;
use mist_synthetic_safetensors_shard::split_mix64::SplitMix64;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::grouped_expert_assignments::GroupedExpertAssignments;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::nvfp4_decompressed_rows_case::Nvfp4DecompressedRowsCase;

#[derive(Clone, Debug)]
pub struct ExpertAssignmentsCase {
    pub token_count: NonZeroU32,
    pub routing: ExpertRouting,
    pub token_experts: Vec<u32>,
}

impl ExpertAssignmentsCase {
    #[must_use]
    pub fn cycling(token_count: NonZeroU32, routing: ExpertRouting) -> Self {
        let ExpertRouting {
            expert_count,
            experts_per_token,
        } = routing;

        Self {
            token_count,
            routing,
            token_experts: (0..token_count.get())
                .flat_map(|token| {
                    let mut experts: Vec<u32> = (0..experts_per_token.get())
                        .map(|rank| (token.saturating_mul(3).saturating_add(rank)) % expert_count)
                        .collect();

                    experts.sort_unstable();

                    experts
                })
                .collect(),
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated, written or read, of weights that cannot be decompressed, or of a kernel that does not run.
    pub fn expert_projection_output_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
        input_column_count: NonZeroU32,
        output_column_count: NonZeroU32,
        output_columns_per_global_scale: NonZeroU32,
    ) -> Result<[Vec<f64>; 2], CudaKernelsTestsError> {
        let assignment_count = NonZeroU32::new(
            u32::try_from(self.token_experts.len())
                .map_err(CudaKernelsTestsError::CaseKeyDimensionExceedsU32)?,
        )
        .ok_or(CudaKernelsTestsError::ElementCountNotNonZeroU32)?;
        let [input_columns, output_columns] =
            [input_column_count, output_column_count].map(|count| usize::try_from(count.get()));
        let input_columns = input_columns.map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let output_columns =
            output_columns.map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let mut generator = SplitMix64::new(53);
        let grouped_inputs: Vec<f32> = (0..self.token_experts.len().saturating_mul(input_columns))
            .map(|_| generator.next_uniform_f32_between_minus_one_and_one())
            .collect();
        let global_scale_columns = usize::try_from(output_columns_per_global_scale.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let experts: Vec<Vec<Nvfp4Rows>> = (0..self.routing.expert_count.get())
            .map(|expert| {
                (0..output_column_count.get() / output_columns_per_global_scale)
                    .map(|projection| {
                        Nvfp4Rows::seeded(
                            u64::from(expert)
                                .saturating_mul(8)
                                .saturating_add(u64::from(projection))
                                .saturating_add(61),
                            global_scale_columns,
                            input_columns,
                            0.25_f32.mul_add(
                                f32::from(u16::try_from(projection).unwrap_or(0)),
                                2.5 + f32::from(u16::try_from(expert).unwrap_or(0)),
                            ),
                        )
                    })
                    .collect()
            })
            .collect();
        let grouped = self.kernel_grouped_assignments(case_device_memory, kernels)?;
        let input_rows =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&grouped_inputs))?;
        let packed_rows = case_device_memory.uploaded(
            &experts
                .iter()
                .flatten()
                .flat_map(|Nvfp4Rows { packed_rows, .. }| packed_rows.clone())
                .collect::<Vec<u8>>(),
        )?;
        let block_scale_rows = case_device_memory.uploaded(
            &experts
                .iter()
                .flatten()
                .flat_map(
                    |Nvfp4Rows {
                         block_scale_rows, ..
                     }| block_scale_rows.clone(),
                )
                .collect::<Vec<u8>>(),
        )?;
        let global_scales = case_device_memory.uploaded(
            &experts
                .iter()
                .flatten()
                .flat_map(|Nvfp4Rows { global_scale, .. }| global_scale.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let output_rows = case_device_memory.allocated(
            self.token_experts
                .len()
                .saturating_mul(output_columns)
                .saturating_mul(size_of::<u16>()),
        )?;

        kernels
            .nvfp4_expert_linear_rows(Nvfp4ExpertLinearRows {
                input_rows: *input_rows,
                weights: Nvfp4ExpertWeights {
                    packed_rows: *packed_rows,
                    block_scale_rows: *block_scale_rows,
                    global_scales: *global_scales,
                    output_columns_per_global_scale,
                },
                routing: self.routing,
                expert_tiles: grouped.expert_tiles(),
                assignment_count,
                input_column_count,
                output_column_count,
                output_rows: *output_rows,
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)?;

        let kernel_rows = case_device_memory.downloaded(&output_rows, &Bf16Dtype)?;
        let expected_rows = self.expected_projection_rows(
            case_device_memory,
            kernels,
            &grouped_inputs,
            experts,
            [
                input_column_count,
                output_column_count,
                output_columns_per_global_scale,
            ],
        )?;

        Ok([kernel_rows, expected_rows])
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated or written, or of a kernel that does not run.
    pub fn kernel_grouped_assignments(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<GroupedExpertAssignments, CudaKernelsTestsError> {
        let assignment_bytes = self.token_experts.len().saturating_mul(size_of::<u32>());
        let tile_bytes = usize::try_from(self.routing.expert_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?
            .saturating_mul(size_of::<u32>())
            .saturating_add(assignment_bytes);
        let token_experts = case_device_memory.uploaded(
            &self
                .token_experts
                .iter()
                .flat_map(|expert| expert.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let grouped = GroupedExpertAssignments {
            grouped_row_token_indices: case_device_memory.allocated(assignment_bytes)?,
            assignment_grouped_row_indices: case_device_memory.allocated(assignment_bytes)?,
            tile_experts: case_device_memory.allocated(tile_bytes)?,
            tile_first_rows: case_device_memory.allocated(tile_bytes)?,
            tile_row_counts: case_device_memory.allocated(tile_bytes)?,
            tile_count: case_device_memory.allocated(size_of::<u32>())?,
        };

        kernels
            .group_expert_assignments(GroupExpertAssignments {
                token_experts: *token_experts,
                routing: self.routing,
                token_count: self.token_count,
                grouped_row_token_indices: *grouped.grouped_row_token_indices,
                assignment_grouped_row_indices: *grouped.assignment_grouped_row_indices,
                expert_tiles: grouped.expert_tiles(),
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)
            .map(|()| grouped)
    }

    #[must_use]
    pub fn reference_assignment_grouped_row_indices(&self) -> Vec<u32> {
        let grouped_assignments = self.reference_grouped_assignments();

        (0_u32..)
            .take(self.token_experts.len())
            .map(|assignment| {
                grouped_assignments
                    .iter()
                    .zip(0_u32..)
                    .find(|&(&grouped, _)| grouped == assignment)
                    .map_or(u32::MAX, |(_, row)| row)
            })
            .collect()
    }

    #[must_use]
    pub fn reference_grouped_row_token_indices(&self) -> Vec<u32> {
        self.reference_grouped_assignments()
            .into_iter()
            .map(|assignment| assignment / self.routing.experts_per_token)
            .collect()
    }

    fn expected_projection_rows(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
        grouped_inputs: &[f32],
        experts: Vec<Vec<Nvfp4Rows>>,
        [
            input_column_count,
            output_column_count,
            output_columns_per_global_scale,
        ]: [NonZeroU32; 3],
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
        let [input_columns, output_columns] =
            [input_column_count, output_column_count].map(|count| usize::try_from(count.get()));
        let input_columns = input_columns.map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let output_columns =
            output_columns.map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let global_scale_columns = usize::try_from(output_columns_per_global_scale.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let grouped_experts = self.reference_grouped_experts();
        let mut expected_rows =
            vec![f64::NAN; self.token_experts.len().saturating_mul(output_columns)];

        for (expert, projections) in (0_u32..).zip(experts) {
            let rows: Vec<usize> = grouped_experts
                .iter()
                .enumerate()
                .filter(|&(_, &grouped_expert)| grouped_expert == expert)
                .map(|(row, _)| row)
                .collect();

            if let Some(row_count) = u32::try_from(rows.len()).ok().and_then(NonZeroU32::new) {
                for (projection, weight) in projections.into_iter().enumerate() {
                    let projection_rows = Nvfp4DecompressedRowsCase {
                        input_rows: rows
                            .iter()
                            .flat_map(|&row| {
                                grouped_inputs
                                    .iter()
                                    .skip(row.saturating_mul(input_columns))
                                    .take(input_columns)
                                    .copied()
                            })
                            .collect(),
                        weight,
                        row_count,
                        input_column_count,
                        output_column_count: output_columns_per_global_scale,
                    }
                    .decompressed_weight_output_rows(case_device_memory, kernels)?;

                    for (&row, values) in rows
                        .iter()
                        .zip(projection_rows.chunks(global_scale_columns))
                    {
                        expected_rows
                            .iter_mut()
                            .skip(
                                row.saturating_mul(output_columns).saturating_add(
                                    projection.saturating_mul(global_scale_columns),
                                ),
                            )
                            .zip(values)
                            .for_each(|(expected, &value)| *expected = value);
                    }
                }
            }
        }

        Ok(expected_rows)
    }

    fn reference_grouped_assignments(&self) -> Vec<u32> {
        (0..self.routing.expert_count.get())
            .flat_map(|expert| {
                self.token_experts
                    .iter()
                    .zip(0_u32..)
                    .filter(move |&(&token_expert, _)| token_expert == expert)
                    .map(|(_, assignment)| assignment)
            })
            .collect()
    }

    fn reference_grouped_experts(&self) -> Vec<u32> {
        self.reference_grouped_assignments()
            .into_iter()
            .map(|assignment| {
                usize::try_from(assignment)
                    .ok()
                    .and_then(|assignment| self.token_experts.get(assignment))
                    .copied()
                    .unwrap_or(u32::MAX)
            })
            .collect()
    }
}
