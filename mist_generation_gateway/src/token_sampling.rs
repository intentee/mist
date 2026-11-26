use mist_token_sampler_top_k_top_p::top_k_top_p_parameters::TopKTopPParameters;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TokenSampling {
    Greedy,
    TopKTopP { parameters: TopKTopPParameters },
}
