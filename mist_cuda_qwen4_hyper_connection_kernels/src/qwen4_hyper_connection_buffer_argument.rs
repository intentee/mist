use std::fmt;

/// Named device-buffer argument checked before launching a Qwen4 hyper-connection kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4HyperConnectionBufferArgument {
    ExpandInputRows,
    ExpandOutputRows,
    GroupedZeroCenteredRmsNormInputRows,
    GroupedZeroCenteredRmsNormOutputRows,
    GroupedZeroCenteredRmsNormUnitOffsetWeight,
    ScaleThenSiluInputRows,
    ScaleThenSiluOutputRows,
    StreamInjectBlockOutput,
    StreamInjectInputStreams,
    StreamInjectLogits,
    StreamInjectOutputStreams,
    StreamMixLogits,
    StreamMixNormedStreams,
    StreamMixOutputRows,
}

impl fmt::Display for Qwen4HyperConnectionBufferArgument {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::ExpandInputRows => "qwen4_expand_hyper_streams.input_rows",
            Self::ExpandOutputRows => "qwen4_expand_hyper_streams.output_rows",
            Self::GroupedZeroCenteredRmsNormInputRows => "qwen4_grouped_rms_norm_rows.input_rows",
            Self::GroupedZeroCenteredRmsNormOutputRows => "qwen4_grouped_rms_norm_rows.output_rows",
            Self::GroupedZeroCenteredRmsNormUnitOffsetWeight => {
                "qwen4_grouped_rms_norm_rows.unit_offset_weight"
            }
            Self::ScaleThenSiluInputRows => "qwen4_scale_silu_rows.input_rows",
            Self::ScaleThenSiluOutputRows => "qwen4_scale_silu_rows.output_rows",
            Self::StreamInjectBlockOutput => "qwen4_hyper_stream_inject.block_output",
            Self::StreamInjectInputStreams => "qwen4_hyper_stream_inject.input_streams",
            Self::StreamInjectLogits => "qwen4_hyper_stream_inject.inject_logits",
            Self::StreamInjectOutputStreams => "qwen4_hyper_stream_inject.output_streams",
            Self::StreamMixLogits => "qwen4_hyper_stream_mix.mix_logits",
            Self::StreamMixNormedStreams => "qwen4_hyper_stream_mix.normed_streams",
            Self::StreamMixOutputRows => "qwen4_hyper_stream_mix.mixed_output",
        })
    }
}
