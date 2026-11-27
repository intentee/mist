use std::num::NonZeroU32;

use thiserror::Error;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ReadoutProgramError {
    #[error(
        "the bias of affine step {step_index} has {bias_rows} rows, not the {weight_rows} rows of its weight"
    )]
    AffineBiasRowsMismatch {
        step_index: usize,
        weight_rows: NonZeroU32,
        bias_rows: NonZeroU32,
    },
    #[error(
        "affine step {step_index} takes {input_width} columns, but its input plane is {plane_width} wide"
    )]
    AffineInputWidthMismatch {
        step_index: usize,
        plane_width: NonZeroU32,
        input_width: NonZeroU32,
    },
    #[error(
        "the bias of layer norm step {step_index} has {bias_rows} rows, not the {weight_rows} rows of its weight"
    )]
    LayerNormBiasRowsMismatch {
        step_index: usize,
        weight_rows: NonZeroU32,
        bias_rows: NonZeroU32,
    },
    #[error(
        "the weight of layer norm step {step_index} has {weight_rows} rows, but its input plane is {plane_width} wide"
    )]
    LayerNormWeightRowsMismatch {
        step_index: usize,
        plane_width: NonZeroU32,
        weight_rows: NonZeroU32,
    },
    #[error("the readout program returns no plane")]
    NothingReturned,
    #[error("the planes the readout program returns are wider than 32 bits")]
    ReturnedWidthOverflow,
    #[error(
        "step {step_index} reads the output of step {read_step_index}, which it does not follow"
    )]
    StepReadsUnwrittenPlane {
        step_index: usize,
        read_step_index: usize,
    },
}
