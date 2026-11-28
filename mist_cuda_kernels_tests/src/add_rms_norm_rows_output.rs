#[derive(Clone, Debug, PartialEq)]
pub struct AddRmsNormRowsOutput {
    pub sum_rows: Vec<f32>,
    pub normalized_rows: Vec<f64>,
}
