use std::num::NonZeroU32;

use crate::readout_affine::ReadoutAffine;
use crate::readout_bias::ReadoutBias;
use crate::readout_layer_norm::ReadoutLayerNorm;
use crate::readout_operation::ReadoutOperation;
use crate::readout_plane::ReadoutPlane;
use crate::readout_plane_disposition::ReadoutPlaneDisposition;
use crate::readout_program_error::ReadoutProgramError;
use crate::readout_step::ReadoutStep;

#[derive(Clone, Debug, PartialEq)]
pub struct ReadoutProgram {
    input_width: NonZeroU32,
    steps: Vec<ReadoutStep>,
    returned_width: NonZeroU32,
}

impl ReadoutProgram {
    /// # Errors
    ///
    /// Returns the [`ReadoutProgramError`] of a step that reads a plane no earlier step writes, of widths that do not agree, or of a program that returns no plane.
    pub fn new(
        input_width: NonZeroU32,
        steps: Vec<ReadoutStep>,
    ) -> Result<Self, ReadoutProgramError> {
        steps
            .iter()
            .enumerate()
            .try_fold(
                Vec::with_capacity(steps.len()),
                |mut plane_widths, (step_index, step)| {
                    Self::input_plane_width(input_width, &plane_widths, step_index, step.input())
                        .and_then(|plane_width| {
                            Self::validate_operation(step_index, plane_width, &step.operation)
                        })
                        .map(|()| {
                            plane_widths.push(step.output_width());

                            plane_widths
                        })
                },
            )
            .and_then(|_plane_widths| {
                steps
                    .iter()
                    .filter(|ReadoutStep { disposition, .. }| {
                        *disposition == ReadoutPlaneDisposition::Returned
                    })
                    .try_fold(0_u32, |returned_width, step| {
                        returned_width
                            .checked_add(step.output_width().get())
                            .ok_or(ReadoutProgramError::ReturnedWidthOverflow)
                    })
            })
            .and_then(|returned_width| {
                NonZeroU32::new(returned_width).ok_or(ReadoutProgramError::NothingReturned)
            })
            .map(|returned_width| Self {
                input_width,
                steps,
                returned_width,
            })
    }

    #[must_use]
    pub const fn input_width(&self) -> NonZeroU32 {
        self.input_width
    }

    #[must_use]
    pub const fn returned_width(&self) -> NonZeroU32 {
        self.returned_width
    }

    #[must_use]
    pub fn steps(&self) -> &[ReadoutStep] {
        &self.steps
    }

    fn input_plane_width(
        input_width: NonZeroU32,
        plane_widths: &[NonZeroU32],
        step_index: usize,
        plane: ReadoutPlane,
    ) -> Result<NonZeroU32, ReadoutProgramError> {
        match plane {
            ReadoutPlane::FinalHiddenStates => Ok(input_width),
            ReadoutPlane::StepOutput {
                step_index: read_step_index,
            } => plane_widths.get(read_step_index).copied().ok_or(
                ReadoutProgramError::StepReadsUnwrittenPlane {
                    step_index,
                    read_step_index,
                },
            ),
        }
    }

    fn validate_operation(
        step_index: usize,
        plane_width: NonZeroU32,
        operation: &ReadoutOperation,
    ) -> Result<(), ReadoutProgramError> {
        match operation {
            ReadoutOperation::Affine(ReadoutAffine {
                input_width,
                weight,
                bias,
                ..
            }) => (*input_width == plane_width)
                .then_some(())
                .ok_or(ReadoutProgramError::AffineInputWidthMismatch {
                    step_index,
                    plane_width,
                    input_width: *input_width,
                })
                .and_then(|()| match bias {
                    ReadoutBias::Rows(bias) => (bias.row_count == weight.row_count)
                        .then_some(())
                        .ok_or(ReadoutProgramError::AffineBiasRowsMismatch {
                            step_index,
                            weight_rows: weight.row_count,
                            bias_rows: bias.row_count,
                        }),
                    ReadoutBias::Zero => Ok(()),
                }),
            ReadoutOperation::LayerNorm(ReadoutLayerNorm { weight, bias, .. }) => {
                (weight.row_count == plane_width)
                    .then_some(())
                    .ok_or(ReadoutProgramError::LayerNormWeightRowsMismatch {
                        step_index,
                        plane_width,
                        weight_rows: weight.row_count,
                    })
                    .and_then(|()| {
                        (bias.row_count == weight.row_count).then_some(()).ok_or(
                            ReadoutProgramError::LayerNormBiasRowsMismatch {
                                step_index,
                                weight_rows: weight.row_count,
                                bias_rows: bias.row_count,
                            },
                        )
                    })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::ReadoutProgram;
    use crate::readout_affine::ReadoutAffine;
    use crate::readout_bias::ReadoutBias;
    use crate::readout_layer_norm::ReadoutLayerNorm;
    use crate::readout_operation::ReadoutOperation;
    use crate::readout_plane::ReadoutPlane;
    use crate::readout_plane_disposition::ReadoutPlaneDisposition;
    use crate::readout_program_error::ReadoutProgramError;
    use crate::readout_step::ReadoutStep;
    use crate::readout_tensor_rows::ReadoutTensorRows;

    fn width(count: u32) -> NonZeroU32 {
        NonZeroU32::new(count).unwrap()
    }

    fn rows(tensor_name: &str, row_count: u32) -> ReadoutTensorRows {
        ReadoutTensorRows {
            tensor_name: tensor_name.to_owned(),
            first_row: 0,
            row_count: width(row_count),
        }
    }

    fn layer_norm(
        input: ReadoutPlane,
        weight_rows: u32,
        bias_rows: u32,
        disposition: ReadoutPlaneDisposition,
    ) -> ReadoutStep {
        ReadoutStep {
            operation: ReadoutOperation::LayerNorm(ReadoutLayerNorm {
                input,
                weight: rows("norm.weight", weight_rows),
                bias: rows("norm.bias", bias_rows),
                epsilon: 1e-5,
            }),
            disposition,
        }
    }

    fn affine(
        input: ReadoutPlane,
        input_width: u32,
        weight_rows: u32,
        bias: ReadoutBias,
    ) -> ReadoutStep {
        ReadoutStep {
            operation: ReadoutOperation::Affine(ReadoutAffine {
                input,
                input_width: width(input_width),
                weight: rows("projection.weight", weight_rows),
                bias,
            }),
            disposition: ReadoutPlaneDisposition::Returned,
        }
    }

    #[test]
    fn returned_width_is_the_sum_of_the_returned_planes() {
        assert_eq!(
            ReadoutProgram::new(
                width(4),
                vec![
                    layer_norm(
                        ReadoutPlane::FinalHiddenStates,
                        4,
                        4,
                        ReadoutPlaneDisposition::Returned
                    ),
                    ReadoutStep {
                        disposition: ReadoutPlaneDisposition::Intermediate,
                        ..affine(
                            ReadoutPlane::StepOutput { step_index: 0 },
                            4,
                            2,
                            ReadoutBias::Zero
                        )
                    },
                    affine(
                        ReadoutPlane::StepOutput { step_index: 1 },
                        2,
                        3,
                        ReadoutBias::Rows(rows("projection.bias", 3))
                    ),
                ]
            )
            .map(|program| program.returned_width()),
            Ok(width(7))
        );
    }

    #[test]
    fn step_reading_a_plane_no_earlier_step_writes_is_rejected() {
        assert_eq!(
            ReadoutProgram::new(
                width(4),
                vec![layer_norm(
                    ReadoutPlane::StepOutput { step_index: 0 },
                    4,
                    4,
                    ReadoutPlaneDisposition::Returned
                )]
            ),
            Err(ReadoutProgramError::StepReadsUnwrittenPlane {
                step_index: 0,
                read_step_index: 0,
            })
        );
    }

    #[test]
    fn affine_input_width_other_than_its_plane_is_rejected() {
        assert_eq!(
            ReadoutProgram::new(
                width(4),
                vec![affine(
                    ReadoutPlane::FinalHiddenStates,
                    3,
                    2,
                    ReadoutBias::Zero
                )]
            ),
            Err(ReadoutProgramError::AffineInputWidthMismatch {
                step_index: 0,
                plane_width: width(4),
                input_width: width(3),
            })
        );
    }

    #[test]
    fn affine_bias_rows_other_than_its_weight_rows_are_rejected() {
        assert_eq!(
            ReadoutProgram::new(
                width(4),
                vec![affine(
                    ReadoutPlane::FinalHiddenStates,
                    4,
                    2,
                    ReadoutBias::Rows(rows("projection.bias", 3))
                )]
            ),
            Err(ReadoutProgramError::AffineBiasRowsMismatch {
                step_index: 0,
                weight_rows: width(2),
                bias_rows: width(3),
            })
        );
    }

    #[test]
    fn layer_norm_weight_rows_other_than_its_plane_width_are_rejected() {
        assert_eq!(
            ReadoutProgram::new(
                width(4),
                vec![layer_norm(
                    ReadoutPlane::FinalHiddenStates,
                    3,
                    3,
                    ReadoutPlaneDisposition::Returned
                )]
            ),
            Err(ReadoutProgramError::LayerNormWeightRowsMismatch {
                step_index: 0,
                plane_width: width(4),
                weight_rows: width(3),
            })
        );
    }

    #[test]
    fn layer_norm_bias_rows_other_than_its_weight_rows_are_rejected() {
        assert_eq!(
            ReadoutProgram::new(
                width(4),
                vec![layer_norm(
                    ReadoutPlane::FinalHiddenStates,
                    4,
                    3,
                    ReadoutPlaneDisposition::Returned
                )]
            ),
            Err(ReadoutProgramError::LayerNormBiasRowsMismatch {
                step_index: 0,
                weight_rows: width(4),
                bias_rows: width(3),
            })
        );
    }

    #[test]
    fn program_returning_no_plane_is_rejected() {
        assert_eq!(
            ReadoutProgram::new(
                width(4),
                vec![layer_norm(
                    ReadoutPlane::FinalHiddenStates,
                    4,
                    4,
                    ReadoutPlaneDisposition::Intermediate
                )]
            ),
            Err(ReadoutProgramError::NothingReturned)
        );
    }

    #[test]
    fn returned_planes_wider_than_32_bits_are_rejected() {
        let returned_layer_norm = layer_norm(
            ReadoutPlane::FinalHiddenStates,
            u32::MAX,
            u32::MAX,
            ReadoutPlaneDisposition::Returned,
        );

        assert_eq!(
            ReadoutProgram::new(
                NonZeroU32::MAX,
                vec![returned_layer_norm.clone(), returned_layer_norm]
            ),
            Err(ReadoutProgramError::ReturnedWidthOverflow)
        );
    }
}
