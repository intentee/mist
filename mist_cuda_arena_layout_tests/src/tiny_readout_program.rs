use std::num::NonZeroU32;

use mist_decision_head_program_ir::readout_affine::ReadoutAffine;
use mist_decision_head_program_ir::readout_bias::ReadoutBias;
use mist_decision_head_program_ir::readout_instruction::ReadoutInstruction;
use mist_decision_head_program_ir::readout_layer_norm::ReadoutLayerNorm;
use mist_decision_head_program_ir::readout_operation::ReadoutOperation;
use mist_decision_head_program_ir::readout_plane::ReadoutPlane;
use mist_decision_head_program_ir::readout_plane_disposition::ReadoutPlaneDisposition;
use mist_decision_head_program_ir::readout_program::ReadoutProgram;
use mist_decision_head_program_ir::readout_program_error::ReadoutProgramError;
use mist_decision_head_program_ir::readout_tensor_rows::ReadoutTensorRows;

fn tensor_rows(tensor_name: &str, row_count: NonZeroU32) -> ReadoutTensorRows {
    ReadoutTensorRows {
        tensor_name: tensor_name.to_owned(),
        first_row: 0,
        row_count,
    }
}

/// # Errors
///
/// Returns the [`ReadoutProgramError`] of a program whose widths do not agree.
pub fn tiny_readout_program(
    input_width: NonZeroU32,
) -> Result<ReadoutProgram, ReadoutProgramError> {
    let projected_width = NonZeroU32::MIN.saturating_add(1);
    let output_width = NonZeroU32::MIN.saturating_add(2);

    ReadoutProgram::new(
        input_width,
        vec![
            ReadoutInstruction {
                operation: ReadoutOperation::LayerNorm(ReadoutLayerNorm {
                    input: ReadoutPlane::FinalHiddenStates,
                    weight: tensor_rows("head_norm.weight", input_width),
                    bias: tensor_rows("head_norm.bias", input_width),
                    epsilon: 1e-5,
                }),
                disposition: ReadoutPlaneDisposition::Returned,
            },
            ReadoutInstruction {
                operation: ReadoutOperation::Affine(ReadoutAffine {
                    input: ReadoutPlane::InstructionOutput {
                        instruction_index: 0,
                    },
                    input_width,
                    weight: tensor_rows("projection.weight", projected_width),
                    bias: ReadoutBias::Zero,
                }),
                disposition: ReadoutPlaneDisposition::Intermediate,
            },
            ReadoutInstruction {
                operation: ReadoutOperation::Affine(ReadoutAffine {
                    input: ReadoutPlane::InstructionOutput {
                        instruction_index: 1,
                    },
                    input_width: projected_width,
                    weight: tensor_rows("output.weight", output_width),
                    bias: ReadoutBias::Rows(tensor_rows("output.bias", output_width)),
                }),
                disposition: ReadoutPlaneDisposition::Returned,
            },
        ],
    )
}
