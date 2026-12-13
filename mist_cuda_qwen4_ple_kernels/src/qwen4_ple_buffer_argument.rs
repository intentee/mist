use std::fmt;

/// Named device-buffer argument checked before launching a Qwen4 PLE kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4PleBufferArgument {
    CommitConvAcceptedTokenCounts,
    CommitConvInput,
    CommitConvSequenceSlots,
    CommitConvSequenceTokenStarts,
    CommitConvStates,
    DequantizeFp8Bytes,
    DequantizeOutputRows,
    DilatedConvGatedValue,
    DilatedConvInput,
    DilatedConvResidualHiddenStates,
    DilatedConvSequenceSlots,
    DilatedConvSequenceTokenCounts,
    DilatedConvSequenceTokenStarts,
    DilatedConvStates,
    DilatedConvWeight,
    SignedSqrtGateNormedKeys,
    SignedSqrtGateNormedQueries,
    SignedSqrtGateOutputRows,
    SignedSqrtGateValueRows,
}

impl fmt::Display for Qwen4PleBufferArgument {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::CommitConvAcceptedTokenCounts => {
                "qwen4_ple_commit_conv_history.accepted_token_counts"
            }
            Self::CommitConvInput => "qwen4_ple_commit_conv_history.conv_input",
            Self::CommitConvSequenceSlots => "qwen4_ple_commit_conv_history.sequence_slots",
            Self::CommitConvSequenceTokenStarts => {
                "qwen4_ple_commit_conv_history.sequence_token_starts"
            }
            Self::CommitConvStates => "qwen4_ple_commit_conv_history.conv_states",
            Self::DequantizeFp8Bytes => "qwen4_dequantize_fp8_ngram_rows.fp8_bytes",
            Self::DequantizeOutputRows => "qwen4_dequantize_fp8_ngram_rows.output_rows",
            Self::DilatedConvGatedValue => "qwen4_ple_dilated_conv1d_silu_add.gated_value",
            Self::DilatedConvInput => "qwen4_ple_dilated_conv1d_silu_add.conv_input",
            Self::DilatedConvResidualHiddenStates => {
                "qwen4_ple_dilated_conv1d_silu_add.residual_hidden_states"
            }
            Self::DilatedConvSequenceSlots => "qwen4_ple_dilated_conv1d_silu_add.sequence_slots",
            Self::DilatedConvSequenceTokenCounts => {
                "qwen4_ple_dilated_conv1d_silu_add.sequence_token_counts"
            }
            Self::DilatedConvSequenceTokenStarts => {
                "qwen4_ple_dilated_conv1d_silu_add.sequence_token_starts"
            }
            Self::DilatedConvStates => "qwen4_ple_dilated_conv1d_silu_add.conv_states",
            Self::DilatedConvWeight => "qwen4_ple_dilated_conv1d_silu_add.conv_weight",
            Self::SignedSqrtGateNormedKeys => "qwen4_ple_signed_sqrt_gate.normed_keys",
            Self::SignedSqrtGateNormedQueries => "qwen4_ple_signed_sqrt_gate.normed_queries",
            Self::SignedSqrtGateOutputRows => "qwen4_ple_signed_sqrt_gate.gated_value_output",
            Self::SignedSqrtGateValueRows => "qwen4_ple_signed_sqrt_gate.value_rows",
        })
    }
}
