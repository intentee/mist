use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_cuda_kernels_tests::rounding_error_bound::RoundingErrorBound;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_decoder_layout::embedding_layout::EmbeddingLayout;
use mist_decoder_layout::lm_head_layout::LmHeadLayout;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_reference_transformer::reference_tensor_values::ReferenceTensorValues;

use crate::prefill_sequence::prefill_sequence;
use crate::step_vectors::step_vectors;
use crate::tiny_cuda_backend::tiny_cuda_backend;
use crate::tiny_cuda_backend_error::TinyCudaBackendError;

/// # Errors
///
/// Returns the [`TinyCudaBackendError`] of a backend, step, decoder layout or synthetic shard that cannot be set up.
pub fn logits_outside_their_rounding_bound(
    architecture: &dyn ModelArchitecture,
) -> Result<Vec<usize>, TinyCudaBackendError> {
    let DecoderLayout {
        embedding: EmbeddingLayout {
            tensor_name, width, ..
        },
        lm_head,
        ..
    } = architecture
        .checked_decoder_layout()
        .ok_or(TinyCudaBackendError::DecoderLayoutNotDerivable)?;
    let lm_head_tensor_name = match lm_head {
        LmHeadLayout::TiedToEmbedding => tensor_name,
        LmHeadLayout::Untied { tensor_name } => tensor_name,
    };
    let mut backend = tiny_cuda_backend(
        architecture,
        8,
        3,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )?;
    let tokens = vec![3, 7, 11, 2, 5];
    let final_hidden_state = step_vectors(
        &mut backend,
        vec![ScheduledSequence {
            readout: SequenceReadout::FinalHiddenStates {
                new_token_offsets: vec![4],
            },
            ..prefill_sequence(0, vec![0], tokens.clone())
        }],
    )
    .map_err(TinyCudaBackendError::StepNotRun)?
    .concat()
    .concat();
    let logits = step_vectors(
        &mut backend,
        vec![ScheduledSequence {
            readout: SequenceReadout::LastNewTokenLogits,
            ..prefill_sequence(0, vec![0], tokens)
        }],
    )
    .map_err(TinyCudaBackendError::StepNotRun)?
    .concat()
    .concat();
    let lm_head_rows = ReferenceTensorValues::read_synthetic_shard(architecture)
        .map_err(TinyCudaBackendError::ReferenceValuesNotRead)?
        .take(lm_head_tensor_name)
        .map_err(TinyCudaBackendError::ReferenceValuesNotRead)?;
    let bound = RoundingErrorBound {
        rounded_operation_count: width.get(),
    };

    Ok(logits
        .iter()
        .zip(lm_head_rows.chunks(final_hidden_state.len()))
        .enumerate()
        .filter(|(_, (logit, row))| {
            let reference: f64 = row
                .iter()
                .zip(&final_hidden_state)
                .map(|(weight, hidden)| weight * hidden)
                .sum();
            let sum_of_absolute_products: f64 = row
                .iter()
                .zip(&final_hidden_state)
                .map(|(weight, hidden)| (weight * hidden).abs())
                .sum();

            (*logit - reference).abs()
                > bound.f32_dot_product_absolute_tolerance(sum_of_absolute_products)
        })
        .map(|(index, _)| index)
        .collect())
}
