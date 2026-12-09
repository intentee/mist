#[derive(Clone, Debug, PartialEq)]
pub struct RoutedToken {
    pub experts: Vec<usize>,
    pub weights: Vec<f64>,
}
