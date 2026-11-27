use std::num::NonZeroU32;

use thiserror::Error;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ReadoutProgramError {
    #[error(
        "the bias of affine instruction {instruction_index} has {bias_rows} rows, not the {weight_rows} rows of its weight"
    )]
    AffineBiasRowsMismatch {
        instruction_index: usize,
        weight_rows: NonZeroU32,
        bias_rows: NonZeroU32,
    },
    #[error(
        "affine instruction {instruction_index} takes {input_width} columns, but its input plane is {plane_width} wide"
    )]
    AffineInputWidthMismatch {
        instruction_index: usize,
        plane_width: NonZeroU32,
        input_width: NonZeroU32,
    },
    #[error(
        "the bias of layer norm instruction {instruction_index} has {bias_rows} rows, not the {weight_rows} rows of its weight"
    )]
    LayerNormBiasRowsMismatch {
        instruction_index: usize,
        weight_rows: NonZeroU32,
        bias_rows: NonZeroU32,
    },
    #[error(
        "the weight of layer norm instruction {instruction_index} has {weight_rows} rows, but its input plane is {plane_width} wide"
    )]
    LayerNormWeightRowsMismatch {
        instruction_index: usize,
        plane_width: NonZeroU32,
        weight_rows: NonZeroU32,
    },
    #[error("the readout program returns no plane")]
    NothingReturned,
    #[error("the planes the readout program returns are wider than 32 bits")]
    ReturnedWidthOverflow,
    #[error(
        "instruction {instruction_index} reads the output of instruction {read_instruction_index}, which it does not follow"
    )]
    InstructionReadsUnwrittenPlane {
        instruction_index: usize,
        read_instruction_index: usize,
    },
}
