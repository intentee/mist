use std::fmt;

/// Named device-buffer argument checked before launching a Qwen4 PLE kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4PleBufferArgument {
    DequantizeFp8Bytes,
    DequantizeOutputRows,
    SignedSqrtGateKeyNormed,
    SignedSqrtGateQueryNormed,
    SignedSqrtGateValueRows,
    SignedSqrtGateOutputRows,
    DilatedConvInput,
    DilatedConvGatedValue,
    DilatedConvWeight,
    DilatedConvStates,
    DilatedConvSequenceSlots,
    DilatedConvSequenceTokenStarts,
    DilatedConvSequenceTokenCounts,
    DilatedConvHiddenStatesIo,
}

impl fmt::Display for Qwen4PleBufferArgument {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::DequantizeFp8Bytes => "qwen4_dequantize_fp8_ngram_rows.fp8_bytes",
            Self::DequantizeOutputRows => "qwen4_dequantize_fp8_ngram_rows.output_rows",
            Self::SignedSqrtGateKeyNormed => "qwen4_ple_signed_sqrt_gate.key_normed",
            Self::SignedSqrtGateQueryNormed => "qwen4_ple_signed_sqrt_gate.query_normed",
            Self::SignedSqrtGateValueRows => "qwen4_ple_signed_sqrt_gate.value_rows",
            Self::SignedSqrtGateOutputRows => "qwen4_ple_signed_sqrt_gate.gated_value_output",
            Self::DilatedConvInput => "qwen4_ple_dilated_conv1d_silu_add.conv_input",
            Self::DilatedConvGatedValue => "qwen4_ple_dilated_conv1d_silu_add.gated_value",
            Self::DilatedConvWeight => "qwen4_ple_dilated_conv1d_silu_add.conv_weight",
            Self::DilatedConvStates => "qwen4_ple_dilated_conv1d_silu_add.conv_states",
            Self::DilatedConvSequenceSlots => "qwen4_ple_dilated_conv1d_silu_add.sequence_slots",
            Self::DilatedConvSequenceTokenStarts => {
                "qwen4_ple_dilated_conv1d_silu_add.sequence_token_starts"
            }
            Self::DilatedConvSequenceTokenCounts => {
                "qwen4_ple_dilated_conv1d_silu_add.sequence_token_counts"
            }
            Self::DilatedConvHiddenStatesIo => "qwen4_ple_dilated_conv1d_silu_add.hidden_states_io",
        })
    }
}
