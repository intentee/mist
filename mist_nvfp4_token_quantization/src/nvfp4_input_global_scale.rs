#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nvfp4InputGlobalScale {
    pub global_scale: f32,
    pub reciprocal_global_scale: f32,
}

impl Nvfp4InputGlobalScale {
    #[must_use]
    pub fn of_global_scale(global_scale: f32) -> Self {
        Self {
            global_scale,
            reciprocal_global_scale: 1.0 / global_scale,
        }
    }

    #[must_use]
    pub fn accumulator_scale_with_weight_global_scale(self, weight_global_scale: f32) -> f32 {
        self.reciprocal_global_scale * (1.0 / weight_global_scale)
    }
}
