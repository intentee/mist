#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpenJevCalibration {
    pub readout_temperature: f64,
    pub yes_or_no_slope: f64,
    pub yes_or_no_bias: f64,
    pub min_yes_or_no_probability: f64,
}

impl Default for OpenJevCalibration {
    fn default() -> Self {
        Self {
            readout_temperature: 0.85,
            yes_or_no_slope: 1.829_074,
            yes_or_no_bias: 0.0,
            min_yes_or_no_probability: 1e-4,
        }
    }
}
