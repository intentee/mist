#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoutedLogit {
    pub expert: u32,
    pub logit: f32,
}
