use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CalibrationStatisticWidths {
    pub hidden: NonZeroU32,
    pub token_mixer_output_projection_input: NonZeroU32,
    pub down_projection_input: NonZeroU32,
}
