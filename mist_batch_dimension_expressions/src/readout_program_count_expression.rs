use std::num::NonZeroU32;

use crate::count_expression::CountExpression;
use crate::readout_program_counts::ReadoutProgramCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadoutProgramCountExpression {
    ChunkRows,
}

impl CountExpression for ReadoutProgramCountExpression {
    type Counts = ReadoutProgramCounts;
    type RoundCounts = ReadoutProgramCounts;

    fn resolve(self, &ReadoutProgramCounts { chunk_rows }: &ReadoutProgramCounts) -> NonZeroU32 {
        match self {
            Self::ChunkRows => chunk_rows,
        }
    }
}
