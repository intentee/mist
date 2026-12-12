use crate::top_k_top_p_spec::TopKTopPSpec;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SamplerLogitReadout {
    EveryLogit,
    HighestAllowedLogit,
    TopKTopPSampled(TopKTopPSpec),
}
