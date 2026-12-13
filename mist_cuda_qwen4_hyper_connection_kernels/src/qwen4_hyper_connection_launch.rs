use crate::add_broadcast_to_hyper_streams::AddBroadcastToHyperStreams;
use crate::expand_hyper_streams::ExpandHyperStreams;
use crate::grouped_zero_centered_rms_norm_rows::GroupedZeroCenteredRmsNormRows;
use crate::hyper_mix_down_silu::HyperMixDownSilu;
use crate::hyper_stream_inject::HyperStreamInject;
use crate::hyper_stream_mix::HyperStreamMix;
use crate::hyper_stream_mix_from_logits::HyperStreamMixFromLogits;
use crate::scale_silu_rows::ScaleSiluRows;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Qwen4HyperConnectionLaunch {
    AddBroadcastToHyperStreams(AddBroadcastToHyperStreams),
    ExpandHyperStreams(ExpandHyperStreams),
    GroupedZeroCenteredRmsNormRows(GroupedZeroCenteredRmsNormRows),
    HyperMixDownSilu(HyperMixDownSilu),
    HyperStreamInject(HyperStreamInject),
    HyperStreamMix(HyperStreamMix),
    HyperStreamMixFromLogits(HyperStreamMixFromLogits),
    ScaleSiluRows(ScaleSiluRows),
}
