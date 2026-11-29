#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nvfp4InputScales {
    pub global_scale: f32,
    pub reciprocal_global_scale: f32,
}

impl Nvfp4InputScales {
    #[must_use]
    pub fn of_global_scale(global_scale: f32) -> Self {
        Self {
            global_scale,
            reciprocal_global_scale: 1.0 / global_scale,
        }
    }
}
