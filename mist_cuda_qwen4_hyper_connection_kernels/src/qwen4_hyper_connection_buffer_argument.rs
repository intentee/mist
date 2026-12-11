use std::fmt;

/// Named device-buffer argument checked before launching a Qwen4 hyper-connection kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4HyperConnectionBufferArgument {
    ExpandInputRows,
    ExpandOutputRows,
    GroupedRmsNormInputRows,
    GroupedRmsNormWeight,
    GroupedRmsNormOutputRows,
    ScaleSiluInputRows,
    ScaleSiluOutputRows,
    StreamMixLogits,
    StreamMixNormedStreams,
    StreamMixOutputRows,
    StreamInjectHyperInput,
    StreamInjectBlockOutput,
    StreamInjectLogits,
    StreamInjectHyperOutput,
}

impl fmt::Display for Qwen4HyperConnectionBufferArgument {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::ExpandInputRows => "qwen4_expand_hyper_streams.input_rows",
            Self::ExpandOutputRows => "qwen4_expand_hyper_streams.output_rows",
            Self::GroupedRmsNormInputRows => "qwen4_grouped_rms_norm_rows.input_rows",
            Self::GroupedRmsNormWeight => "qwen4_grouped_rms_norm_rows.weight",
            Self::GroupedRmsNormOutputRows => "qwen4_grouped_rms_norm_rows.output_rows",
            Self::ScaleSiluInputRows => "qwen4_scale_silu_rows.input_rows",
            Self::ScaleSiluOutputRows => "qwen4_scale_silu_rows.output_rows",
            Self::StreamMixLogits => "qwen4_hyper_stream_mix.mix_logits",
            Self::StreamMixNormedStreams => "qwen4_hyper_stream_mix.normed_streams",
            Self::StreamMixOutputRows => "qwen4_hyper_stream_mix.mixed_output",
            Self::StreamInjectHyperInput => "qwen4_hyper_stream_inject.hyper_input",
            Self::StreamInjectBlockOutput => "qwen4_hyper_stream_inject.block_output",
            Self::StreamInjectLogits => "qwen4_hyper_stream_inject.inject_logits",
            Self::StreamInjectHyperOutput => "qwen4_hyper_stream_inject.hyper_output",
        })
    }
}
