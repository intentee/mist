#[derive(Clone, Debug, PartialEq)]
pub struct RoutedToken {
    pub experts: Vec<u32>,
    pub weights: Vec<f64>,
}
