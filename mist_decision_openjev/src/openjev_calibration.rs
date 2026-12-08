#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpenJevCalibration {
    pub readout_temperature: f64,
    pub yes_or_no_slope: f64,
    pub yes_or_no_bias: f64,
    pub min_yes_or_no_probability: f64,
}
