#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SamplerLogitReadout {
    EveryLogit,
    HighestAllowedLogit,
}
