#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoutedExpert {
    pub expert_index: usize,
    pub logit: f64,
}
