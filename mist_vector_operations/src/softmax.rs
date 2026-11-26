#[must_use]
pub fn softmax(values: &[f64]) -> Vec<f64> {
    let highest_value = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exponentials: Vec<f64> = values
        .iter()
        .map(|value| (value - highest_value).exp())
        .collect();
    let normalizer: f64 = exponentials.iter().sum();

    exponentials
        .iter()
        .map(|exponential| exponential / normalizer)
        .collect()
}
