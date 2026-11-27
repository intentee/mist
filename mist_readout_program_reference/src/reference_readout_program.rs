use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use mist_affine_map::affine_map::AffineMap;
use mist_readout_program::readout_affine::ReadoutAffine;
use mist_readout_program::readout_bias::ReadoutBias;
use mist_readout_program::readout_instruction::ReadoutInstruction;
use mist_readout_program::readout_layer_norm::ReadoutLayerNorm;
use mist_readout_program::readout_operation::ReadoutOperation;
use mist_readout_program::readout_plane::ReadoutPlane;
use mist_readout_program::readout_plane_disposition::ReadoutPlaneDisposition;
use mist_readout_program::readout_program::ReadoutProgram;
use mist_readout_program::readout_tensor_rows::ReadoutTensorRows;
use mist_safetensors_checkpoint::located_tensor::LocatedTensor;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_vector_operations::layer_norm::LayerNorm;

use crate::reference_readout_instruction::ReferenceReadoutInstruction;
use crate::reference_readout_operation::ReferenceReadoutOperation;
use crate::reference_readout_program_error::ReferenceReadoutProgramError;

#[derive(Clone, Debug, PartialEq)]
struct TensorRows {
    values: Vec<f64>,
    columns: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceReadoutProgram {
    pub instructions: Vec<ReferenceReadoutInstruction>,
}

impl ReferenceReadoutProgram {
    /// # Errors
    ///
    /// Returns the [`ReferenceReadoutProgramError`] of a tensor the checkpoint lacks or cannot read, of rows outside their tensor, or of an affine weight whose columns differ from its instruction's input width.
    pub fn read(
        program: &ReadoutProgram,
        checkpoint: &ValidatedSafetensorsCheckpoint,
    ) -> Result<Self, ReferenceReadoutProgramError> {
        let mut tensor_values = BTreeMap::new();
        let mut instructions = Vec::with_capacity(program.instructions().len());

        for ReadoutInstruction {
            operation,
            disposition,
        } in program.instructions()
        {
            let (input, operation) = match operation {
                ReadoutOperation::Affine(ReadoutAffine {
                    input,
                    input_width,
                    weight,
                    bias,
                }) => {
                    let weight_rows = Self::rows(checkpoint, &mut tensor_values, weight)?;
                    let input_width = NonZeroUsize::try_from(*input_width)
                        .map_err(ReferenceReadoutProgramError::DimensionExceedsUsize)?;

                    if weight_rows.columns != input_width.get() {
                        return Err(ReferenceReadoutProgramError::AffineWeightColumnsMismatch {
                            tensor_name: weight.tensor_name.clone(),
                            weight_columns: weight_rows.columns,
                            input_width: input_width.get(),
                        });
                    }

                    let bias = match bias {
                        ReadoutBias::Rows(bias) => {
                            Self::rows(checkpoint, &mut tensor_values, bias)?.values
                        }
                        ReadoutBias::Zero => vec![
                            0.0;
                            usize::try_from(weight.row_count.get()).map_err(
                                ReferenceReadoutProgramError::DimensionExceedsUsize
                            )?
                        ],
                    };

                    (
                        *input,
                        ReferenceReadoutOperation::Affine(AffineMap {
                            weight: weight_rows.values,
                            bias,
                            input_width,
                        }),
                    )
                }
                ReadoutOperation::LayerNorm(ReadoutLayerNorm {
                    input,
                    weight,
                    bias,
                    epsilon,
                }) => (
                    *input,
                    ReferenceReadoutOperation::LayerNorm(LayerNorm {
                        weight: Self::rows(checkpoint, &mut tensor_values, weight)?.values,
                        bias: Self::rows(checkpoint, &mut tensor_values, bias)?.values,
                        epsilon: *epsilon,
                        width: f64::from(weight.row_count.get()),
                    }),
                ),
            };

            instructions.push(ReferenceReadoutInstruction {
                input,
                operation,
                disposition: *disposition,
            });
        }

        Ok(Self { instructions })
    }

    /// # Errors
    ///
    /// Returns [`ReferenceReadoutProgramError::PlaneNotWritten`] when a instruction reads a plane no earlier instruction wrote.
    pub fn execute(
        &self,
        final_hidden_state: &[f64],
    ) -> Result<Vec<f64>, ReferenceReadoutProgramError> {
        let mut planes: Vec<Vec<f64>> = Vec::with_capacity(self.instructions.len());
        let mut returned = Vec::new();

        for (instruction_index, instruction) in self.instructions.iter().enumerate() {
            let input = match instruction.input {
                ReadoutPlane::FinalHiddenStates => final_hidden_state,
                ReadoutPlane::InstructionOutput {
                    instruction_index: read_instruction_index,
                } => planes
                    .get(read_instruction_index)
                    .ok_or(ReferenceReadoutProgramError::PlaneNotWritten { instruction_index })?,
            };
            let output = match &instruction.operation {
                ReferenceReadoutOperation::Affine(map) => map.apply(input),
                ReferenceReadoutOperation::LayerNorm(norm) => norm.normalize(input),
            };

            if instruction.disposition == ReadoutPlaneDisposition::Returned {
                returned.extend_from_slice(&output);
            }

            planes.push(output);
        }

        Ok(returned)
    }

    fn rows(
        ValidatedSafetensorsCheckpoint { tensors }: &ValidatedSafetensorsCheckpoint,
        tensor_values: &mut BTreeMap<String, TensorRows>,
        ReadoutTensorRows {
            tensor_name,
            first_row,
            row_count,
        }: &ReadoutTensorRows,
    ) -> Result<TensorRows, ReferenceReadoutProgramError> {
        if !tensor_values.contains_key(tensor_name) {
            let located_tensor = tensors
                .iter()
                .find(|LocatedTensor { schema_entry, .. }| &schema_entry.name == tensor_name)
                .ok_or_else(|| ReferenceReadoutProgramError::TensorMissing {
                    tensor_name: tensor_name.clone(),
                })?;
            let columns = match located_tensor.schema_entry.shape.as_slice() {
                [_, columns] => usize::try_from(*columns)
                    .map_err(ReferenceReadoutProgramError::DimensionExceedsUsize)?,
                _ => 1,
            };
            let values = located_tensor
                .read_values()
                .map_err(ReferenceReadoutProgramError::TensorNotReadable)?;

            tensor_values.insert(tensor_name.clone(), TensorRows { values, columns });
        }

        let TensorRows { values, columns } = tensor_values.get(tensor_name).ok_or_else(|| {
            ReferenceReadoutProgramError::TensorMissing {
                tensor_name: tensor_name.clone(),
            }
        })?;
        let first_row = usize::try_from(*first_row)
            .map_err(ReferenceReadoutProgramError::DimensionExceedsUsize)?;
        let row_count = usize::try_from(row_count.get())
            .map_err(ReferenceReadoutProgramError::DimensionExceedsUsize)?;
        let tensor_rows = values.len().checked_div(*columns).ok_or_else(|| {
            ReferenceReadoutProgramError::TensorWithoutColumns {
                tensor_name: tensor_name.clone(),
            }
        })?;
        let outside_tensor = || ReferenceReadoutProgramError::TensorRowsOutsideTensor {
            tensor_name: tensor_name.clone(),
            first_row,
            row_count,
            tensor_rows,
        };
        let end_row = first_row
            .checked_add(row_count)
            .filter(|&end_row| end_row <= tensor_rows)
            .ok_or_else(outside_tensor)?;
        let start = first_row.checked_mul(*columns).ok_or_else(outside_tensor)?;
        let end = end_row.checked_mul(*columns).ok_or_else(outside_tensor)?;

        values
            .get(start..end)
            .map(|values| TensorRows {
                values: values.to_vec(),
                columns: *columns,
            })
            .ok_or_else(outside_tensor)
    }
}
