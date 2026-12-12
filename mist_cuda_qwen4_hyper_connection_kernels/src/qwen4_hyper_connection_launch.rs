use crate::expand_hyper_streams::ExpandHyperStreams;
use crate::grouped_zero_centered_rms_norm_rows::GroupedZeroCenteredRmsNormRows;
use crate::hyper_stream_inject::HyperStreamInject;
use crate::hyper_stream_mix::HyperStreamMix;
use crate::scale_then_silu_rows::ScaleThenSiluRows;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Qwen4HyperConnectionLaunch {
    ExpandHyperStreams(ExpandHyperStreams),
    GroupedZeroCenteredRmsNormRows(GroupedZeroCenteredRmsNormRows),
    HyperStreamInject(HyperStreamInject),
    HyperStreamMix(HyperStreamMix),
    ScaleThenSiluRows(ScaleThenSiluRows),
}
