use crate::expand_hyper_streams::ExpandHyperStreams;
use crate::grouped_rms_norm_rows::GroupedRmsNormRows;
use crate::hyper_stream_inject::HyperStreamInject;
use crate::hyper_stream_mix::HyperStreamMix;
use crate::scale_silu_rows::ScaleSiluRows;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Qwen4HyperConnectionLaunch {
    ExpandHyperStreams(ExpandHyperStreams),
    GroupedRmsNormRows(GroupedRmsNormRows),
    HyperStreamInject(HyperStreamInject),
    HyperStreamMix(HyperStreamMix),
    ScaleSiluRows(ScaleSiluRows),
}
