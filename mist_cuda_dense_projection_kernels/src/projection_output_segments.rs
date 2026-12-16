use std::num::NonZeroU32;

use crate::constants::SPLIT_OUTPUT_SEGMENT_COUNT;
use crate::projection_output_segment::ProjectionOutputSegment;
use crate::projection_output_segments_parameter::ProjectionOutputSegmentsParameter;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProjectionOutputSegments {
    Two([ProjectionOutputSegment; 2]),
    Three([ProjectionOutputSegment; 3]),
    Four([ProjectionOutputSegment; SPLIT_OUTPUT_SEGMENT_COUNT]),
}

impl ProjectionOutputSegments {
    #[must_use]
    pub fn output_column_count(&self) -> NonZeroU32 {
        match self {
            Self::Two([first_segment, later_segments @ ..]) => {
                Self::column_count_of(first_segment, later_segments)
            }
            Self::Three([first_segment, later_segments @ ..]) => {
                Self::column_count_of(first_segment, later_segments)
            }
            Self::Four([first_segment, later_segments @ ..]) => {
                Self::column_count_of(first_segment, later_segments)
            }
        }
    }

    #[must_use]
    pub const fn segments(&self) -> &[ProjectionOutputSegment] {
        match self {
            Self::Two(segments) => segments,
            Self::Three(segments) => segments,
            Self::Four(segments) => segments,
        }
    }

    pub(crate) fn kernel_parameter(&self) -> ProjectionOutputSegmentsParameter {
        match *self {
            Self::Two(
                [
                    ProjectionOutputSegment {
                        output_column_count: first_column_count,
                        output_rows: first_rows,
                    },
                    ProjectionOutputSegment {
                        output_column_count: second_column_count,
                        output_rows: second_rows,
                    },
                ],
            ) => {
                let first_end_column = first_column_count.get();
                let second_end_column = first_end_column.saturating_add(second_column_count.get());

                ProjectionOutputSegmentsParameter {
                    output_rows: [
                        first_rows.device_pointer,
                        second_rows.device_pointer,
                        second_rows.device_pointer,
                        second_rows.device_pointer,
                    ],
                    end_columns: [
                        first_end_column,
                        second_end_column,
                        second_end_column,
                        second_end_column,
                    ],
                }
            }
            Self::Three(
                [
                    ProjectionOutputSegment {
                        output_column_count: first_column_count,
                        output_rows: first_rows,
                    },
                    ProjectionOutputSegment {
                        output_column_count: second_column_count,
                        output_rows: second_rows,
                    },
                    ProjectionOutputSegment {
                        output_column_count: third_column_count,
                        output_rows: third_rows,
                    },
                ],
            ) => {
                let first_end_column = first_column_count.get();
                let second_end_column = first_end_column.saturating_add(second_column_count.get());
                let third_end_column = second_end_column.saturating_add(third_column_count.get());

                ProjectionOutputSegmentsParameter {
                    output_rows: [
                        first_rows.device_pointer,
                        second_rows.device_pointer,
                        third_rows.device_pointer,
                        third_rows.device_pointer,
                    ],
                    end_columns: [
                        first_end_column,
                        second_end_column,
                        third_end_column,
                        third_end_column,
                    ],
                }
            }
            Self::Four(segments) => {
                let mut end_column = 0_u32;

                ProjectionOutputSegmentsParameter {
                    output_rows: segments.map(|ProjectionOutputSegment { output_rows, .. }| {
                        output_rows.device_pointer
                    }),
                    end_columns: segments.map(
                        |ProjectionOutputSegment {
                             output_column_count,
                             ..
                         }| {
                            end_column = end_column.saturating_add(output_column_count.get());

                            end_column
                        },
                    ),
                }
            }
        }
    }

    fn column_count_of(
        &ProjectionOutputSegment {
            output_column_count: first_segment_column_count,
            ..
        }: &ProjectionOutputSegment,
        later_segments: &[ProjectionOutputSegment],
    ) -> NonZeroU32 {
        later_segments.iter().fold(
            first_segment_column_count,
            |output_column_count,
             &ProjectionOutputSegment {
                 output_column_count: segment_column_count,
                 ..
             }| output_column_count.saturating_add(segment_column_count.get()),
        )
    }
}
