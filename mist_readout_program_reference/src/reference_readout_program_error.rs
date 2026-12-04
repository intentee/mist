use std::num::TryFromIntError;

use thiserror::Error;

use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

#[derive(Debug, Error)]
pub enum ReferenceReadoutProgramError {
    #[error(
        "the affine weight {tensor_name} has {weight_columns} columns, not the {input_width} its instruction takes"
    )]
    AffineWeightColumnsMismatch {
        tensor_name: String,
        weight_columns: usize,
        input_width: usize,
    },
    #[error("a dimension of a readout program tensor does not fit usize")]
    DimensionExceedsUsize(#[source] TryFromIntError),
    #[error("instruction {instruction_index} reads a plane that no earlier instruction wrote")]
    PlaneNotWritten { instruction_index: usize },
    #[error("a readout program tensor is not in the checkpoint")]
    TensorNotLocated(#[source] SafetensorsCheckpointError),
    #[error("a readout program tensor cannot be read")]
    TensorNotReadable(#[source] SafetensorsCheckpointError),
    #[error(
        "the rows {first_row}..{first_row}+{row_count} of {tensor_name} lie outside its {tensor_rows} rows"
    )]
    TensorRowsOutsideTensor {
        tensor_name: String,
        first_row: usize,
        row_count: usize,
        tensor_rows: usize,
    },
    #[error("the readout program tensor {tensor_name} has no columns")]
    TensorWithoutColumns { tensor_name: String },
}
