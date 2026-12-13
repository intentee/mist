use std::fmt;

/// Named device-buffer argument checked before launching a Qwen4 hyper-connection kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4HyperConnectionBufferArgument {
    AddBroadcastOutputRows,
    AddBroadcastRows,
    AddBroadcastStreamRows,
    ExpandInputRows,
    ExpandOutputRows,
    GroupedZeroCenteredRmsNormInputRows,
    GroupedZeroCenteredRmsNormOutputRows,
    GroupedZeroCenteredRmsNormUnitOffsetWeight,
    MixDownNormedStreams,
    MixDownOutputRows,
    MixDownWeight,
    ScaleSiluInputRows,
    ScaleSiluOutputRows,
    StreamInjectBlockOutput,
    StreamInjectInputStreams,
    StreamInjectNormedStreams,
    StreamInjectOutputStreams,
    StreamInjectWeight,
    StreamMixFromLogitsInputLogits,
    StreamMixFromLogitsNormedStreams,
    StreamMixFromLogitsOutputRows,
    StreamMixLowRankRows,
    StreamMixNormedStreams,
    StreamMixOutputRows,
    StreamMixUpWeight,
}

impl fmt::Display for Qwen4HyperConnectionBufferArgument {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::AddBroadcastOutputRows => "qwen4_add_broadcast_to_hyper_streams.output_rows",
            Self::AddBroadcastRows => "qwen4_add_broadcast_to_hyper_streams.broadcast_rows",
            Self::AddBroadcastStreamRows => "qwen4_add_broadcast_to_hyper_streams.stream_rows",
            Self::ExpandInputRows => "qwen4_expand_hyper_streams.input_rows",
            Self::ExpandOutputRows => "qwen4_expand_hyper_streams.output_rows",
            Self::GroupedZeroCenteredRmsNormInputRows => "qwen4_grouped_rms_norm_rows.input_rows",
            Self::GroupedZeroCenteredRmsNormOutputRows => "qwen4_grouped_rms_norm_rows.output_rows",
            Self::GroupedZeroCenteredRmsNormUnitOffsetWeight => {
                "qwen4_grouped_rms_norm_rows.unit_offset_weight"
            }
            Self::MixDownNormedStreams => "qwen4_hyper_mix_down_silu.normed_streams",
            Self::MixDownOutputRows => "qwen4_hyper_mix_down_silu.output_rows",
            Self::MixDownWeight => "qwen4_hyper_mix_down_silu.mix_down_weight",
            Self::ScaleSiluInputRows => "qwen4_scale_silu_rows.input_rows",
            Self::ScaleSiluOutputRows => "qwen4_scale_silu_rows.output_rows",
            Self::StreamInjectBlockOutput => "qwen4_hyper_stream_inject.block_output",
            Self::StreamInjectInputStreams => "qwen4_hyper_stream_inject.input_streams",
            Self::StreamInjectNormedStreams => "qwen4_hyper_stream_inject.normed_streams",
            Self::StreamInjectOutputStreams => "qwen4_hyper_stream_inject.output_streams",
            Self::StreamInjectWeight => "qwen4_hyper_stream_inject.block_inject_weight",
            Self::StreamMixFromLogitsInputLogits => "qwen4_hyper_stream_mix_from_logits.mix_logits",
            Self::StreamMixFromLogitsNormedStreams => {
                "qwen4_hyper_stream_mix_from_logits.normed_streams"
            }
            Self::StreamMixFromLogitsOutputRows => {
                "qwen4_hyper_stream_mix_from_logits.mixed_output"
            }
            Self::StreamMixLowRankRows => "qwen4_hyper_stream_mix.low_rank_rows",
            Self::StreamMixNormedStreams => "qwen4_hyper_stream_mix.normed_streams",
            Self::StreamMixOutputRows => "qwen4_hyper_stream_mix.mixed_output",
            Self::StreamMixUpWeight => "qwen4_hyper_stream_mix.mix_up_weight",
        })
    }
}
