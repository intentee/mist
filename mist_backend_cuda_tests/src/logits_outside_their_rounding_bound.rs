use mist_backend::backend::Backend;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_kernel_families_tests::rounding_error_bound::RoundingErrorBound;
use mist_f64_transformer::reference_tensor_values::ReferenceTensorValues;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;
use mist_transformer_decoder_tensor_inventory::embedding_layout::EmbeddingLayout;
use mist_transformer_decoder_tensor_inventory::lm_head_layout::LmHeadLayout;

use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::prefill_sequence::prefill_sequence;
use crate::step_vectors::step_vectors;
use crate::tiny_cuda_backend::tiny_cuda_backend_of_decoder;
use crate::tiny_decoder_layout_and_tensor_schemas::tiny_decoder_layout_and_tensor_schemas;
use crate::tiny_recurrent_state_pages::tiny_recurrent_state_pages;

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] of a backend, step, decoder layout or synthetic shard that cannot be set up.
pub fn logits_outside_their_rounding_bound(
    architecture: &dyn ModelArchitecture,
) -> Result<Vec<usize>, CudaBackendTestsError> {
    let decoder_layout_and_tensor_schemas = tiny_decoder_layout_and_tensor_schemas(architecture)?;
    let DecoderLayoutAndTensorSchemas {
        decoder_layout:
            DecoderLayout {
                embedding:
                    EmbeddingLayout {
                        tensor_name, width, ..
                    },
                lm_head,
                ..
            },
        tensor_schemas,
    } = &decoder_layout_and_tensor_schemas;
    let lm_head_tensor_name = match lm_head {
        LmHeadLayout::NotInModel => return Err(CudaBackendTestsError::LmHeadNotInModel),
        LmHeadLayout::TiedToEmbedding => tensor_name,
        LmHeadLayout::Untied { tensor_name } => tensor_name,
    };
    let mut backend = tiny_cuda_backend_of_decoder(
        &decoder_layout_and_tensor_schemas,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )?;
    let tokens = vec![3, 7, 11, 2, 5];
    let recurrent_state_pages = tiny_recurrent_state_pages(&backend.profile(), 0)?;
    let final_hidden_state = step_vectors(
        &mut backend,
        vec![ScheduledSequence {
            readout: SequenceReadout::FinalHiddenStates {
                new_token_offsets: vec![4],
            },
            ..prefill_sequence(0, vec![0], recurrent_state_pages.clone(), tokens.clone())
        }],
    )
    .map_err(CudaBackendTestsError::StepNotRun)?
    .concat()
    .concat();
    let logits = step_vectors(
        &mut backend,
        vec![ScheduledSequence {
            readout: SequenceReadout::LastNewTokenLogits,
            ..prefill_sequence(0, vec![0], recurrent_state_pages, tokens)
        }],
    )
    .map_err(CudaBackendTestsError::StepNotRun)?
    .concat()
    .concat();
    let lm_head_rows = ReferenceTensorValues::read_synthetic_shard(tensor_schemas)
        .map_err(CudaBackendTestsError::ReferenceValuesNotRead)?
        .take(lm_head_tensor_name.clone())
        .map_err(CudaBackendTestsError::ReferenceValuesNotRead)?;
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
