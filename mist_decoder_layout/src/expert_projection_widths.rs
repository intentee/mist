use crate::projection_input_width::ProjectionInputWidth;
use crate::projection_shape::ProjectionShape;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExpertProjectionWidths {
    pub hidden: ProjectionInputWidth,
    pub intermediate: ProjectionInputWidth,
}

impl ExpertProjectionWidths {
    #[must_use]
    pub const fn down_shape(&self) -> ProjectionShape {
        ProjectionShape {
            input_width: self.intermediate,
            output_width: self.hidden.columns(),
        }
    }

    #[must_use]
    pub const fn gate_or_up_shape(&self) -> ProjectionShape {
        ProjectionShape {
            input_width: self.hidden,
            output_width: self.intermediate.columns(),
        }
    }
}
