use std::error::Error;
use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use mist_cuda_gated_delta_rule_kernels::delta_rule_states::DeltaRuleStates;
use mist_cuda_gated_delta_rule_kernels::delta_rule_token_inputs::DeltaRuleTokenInputs;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_heads::GatedDeltaRuleHeads;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_launch::GatedDeltaRuleLaunch;
use mist_cuda_gated_delta_rule_kernels::mid_segment_snapshot_saves::MidSegmentSnapshotSaves;
use mist_cuda_gated_delta_rule_kernels::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::recurrent_state_fragments::RecurrentStateFragments;
use mist_cuda_gated_delta_rule_kernels::segment_chunks::SegmentChunks;
use mist_cuda_gated_delta_rule_kernels::slotted_sequences::SlottedSequences;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_segment_chunk::segment_chunk::SegmentChunk;

const TOTAL_TOKENS: u32 = 24;
const QK_HEADS: u32 = 2;
const VALUE_HEADS: u32 = 4;
const KEY_DIM: u32 = 16;
const VALUE_DIM: u32 = 16;
const ROW_COLUMNS: u32 = (2 * QK_HEADS * KEY_DIM) + (VALUE_HEADS * VALUE_DIM);

fn build_synthetic_inputs(token_count: u32) -> SyntheticGdnInputs {
    let total_bf16 = (token_count as usize).saturating_mul(ROW_COLUMNS as usize);
    let qkv_f32: Vec<f32> = (0..total_bf16)
        .map(|idx| {
            let centered = f32::from(u16::try_from(idx % 29).unwrap_or(0)) - 14.0_f32;
            centered * 0.0625_f32
        })
        .collect();
    let gate_count = (token_count as usize).saturating_mul(VALUE_HEADS as usize);
    let gate_bytes: Vec<u8> = (0..gate_count)
        .flat_map(|idx| {
            let log_decay = f32::mul_add(
                f32::from(u16::try_from(idx % 7).unwrap_or(0)),
                -0.02_f32,
                -0.05_f32,
            );
            let beta = f32::mul_add(
                f32::from(u16::try_from(idx % 5).unwrap_or(0)),
                0.1_f32,
                0.15_f32,
            );
            [log_decay.to_le_bytes(), beta.to_le_bytes()].concat()
        })
        .collect();
    SyntheticGdnInputs {
        qkv_bytes: Bf16Dtype.encode_from_f32(&qkv_f32),
        gate_bytes,
    }
}

fn verify_boundary_case(
    kernels: &KernelFamilies,
    stream: &CudaStream,
    ws: &GdnDeferredBoundaryWorkspace,
    f16_state: bool,
    first_row: u32,
    verify_tokens: u32,
    accepted: u32,
) -> Result<(), Box<dyn Error>> {
    let device = kernels.device();
    let run = |slot, start_token, seg_tokens, defer_state_update| {
        ws.run_segment(
            kernels,
            stream,
            SegmentLaunch {
                slot,
                start_token,
                seg_tokens,
                defer_state_update,
                f16_state,
            },
        )
    };

    ws.zero_states(device)?;
    let _: Vec<u8> = run(0, 0, first_row, false)?;
    let _: Vec<u8> = run(1, 0, first_row, false)?;

    let deferred_out = run(1, first_row, verify_tokens, true)?;
    let mut ref_out = Vec::new();
    for step in 0..verify_tokens {
        ref_out.extend(run(0, first_row.saturating_add(step), 1, false)?);
    }
    if deferred_out != ref_out {
        return Err(format!(
            "deferred VerifyK outputs diverged (f16={f16_state}, first_row={first_row}, verify_tokens={verify_tokens})"
        )
        .into());
    }

    let end_row = first_row.saturating_add(accepted);
    if end_row >= 16 {
        let pass0_tokens = 16_u32.saturating_sub(first_row);
        let _: Vec<u8> = run(1, first_row, pass0_tokens, false)?;
        let pass1_tokens = end_row.saturating_sub(16);
        if pass1_tokens > 0 {
            let _: Vec<u8> = run(1, 16, pass1_tokens, false)?;
        }
    }

    for alloc in ws
        .slot_fragments
        .iter()
        .take(((VALUE_HEADS * 2) + QK_HEADS) as usize)
    {
        device.zero_memory(alloc)?;
    }
    let _: Vec<u8> = run(0, 0, first_row, false)?;
    for step in 0..accepted {
        let _: Vec<u8> = run(0, first_row.saturating_add(step), 1, false)?;
    }
    let followup_pos = first_row.saturating_add(accepted);
    if run(1, followup_pos, 1, false)? != run(0, followup_pos, 1, false)? {
        return Err(format!(
            "post-commit follow-up diverged (f16={f16_state}, first_row={first_row}, verify_tokens={verify_tokens}, accepted={accepted})"
        )
        .into());
    }
    Ok(())
}

struct SyntheticGdnInputs {
    qkv_bytes: Vec<u8>,
    gate_bytes: Vec<u8>,
}

#[derive(Clone, Copy)]
struct SegmentLaunch {
    slot: u32,
    start_token: u32,
    seg_tokens: u32,
    defer_state_update: bool,
    f16_state: bool,
}

struct GdnDeferredBoundaryWorkspace {
    qkv_rows: CudaDeviceAllocation,
    token_gates: CudaDeviceAllocation,
    token_positions: CudaDeviceAllocation,
    norm_q: CudaDeviceAllocation,
    norm_k: CudaDeviceAllocation,
    residual_weights: CudaDeviceAllocation,
    query_coefficients: CudaDeviceAllocation,
    decays_to_chunk_end: CudaDeviceAllocation,
    decays_since_chunk_start: CudaDeviceAllocation,
    outputs: CudaDeviceAllocation,
    zeros: CudaDeviceAllocation,
    identity_chunks: CudaDeviceAllocation,
    seq_slots: CudaDeviceAllocation,
    seq_starts: CudaDeviceAllocation,
    seq_counts: CudaDeviceAllocation,
    slot_fragments: Vec<CudaDeviceAllocation>,
    fragment_addresses: CudaDeviceAllocation,
}

impl GdnDeferredBoundaryWorkspace {
    fn allocate(device: &CudaDevice) -> Result<Self, Box<dyn Error>> {
        let mem = KernelCaseDeviceMemory { device };
        let SyntheticGdnInputs {
            qkv_bytes,
            gate_bytes,
        } = build_synthetic_inputs(TOTAL_TOKENS);
        let pos_bytes: Vec<u8> = (0..TOTAL_TOKENS).flat_map(u32::to_le_bytes).collect();
        let chunk_bytes: Vec<u8> = [
            SegmentChunk {
                sequence: 0,
                chunk_of_segment: 0,
            }
            .to_device_words(),
            SegmentChunk {
                sequence: 0,
                chunk_of_segment: 1,
            }
            .to_device_words(),
        ]
        .into_iter()
        .flatten()
        .flat_map(u32::to_le_bytes)
        .collect();

        let state_bytes = (KEY_DIM as usize)
            .saturating_mul(VALUE_DIM as usize)
            .saturating_mul(size_of::<f32>());
        let open_rows_bytes = 16_usize
            .saturating_mul(VALUE_DIM as usize)
            .saturating_add(16)
            .saturating_add(16_usize.saturating_mul(16))
            .saturating_mul(size_of::<f32>());
        let open_keys_bytes = 16_usize
            .saturating_mul(KEY_DIM as usize)
            .saturating_mul(size_of::<u16>());

        let mut slot_fragments = Vec::new();
        let mut ptr_words: Vec<u64> = Vec::new();
        for _slot in 0_u32..2 {
            for _head in 0..VALUE_HEADS {
                let alloc = mem.allocated(state_bytes)?;
                ptr_words.push(alloc.device_pointer);
                slot_fragments.push(alloc);
            }
            for _head in 0..VALUE_HEADS {
                let alloc = mem.allocated(open_rows_bytes)?;
                ptr_words.push(alloc.device_pointer);
                slot_fragments.push(alloc);
            }
            for _head in 0..QK_HEADS {
                let alloc = mem.allocated(open_keys_bytes)?;
                ptr_words.push(alloc.device_pointer);
                slot_fragments.push(alloc);
            }
        }
        let ptr_bytes: Vec<u8> = ptr_words.into_iter().flat_map(u64::to_le_bytes).collect();
        let normalized_head_bytes = (TOTAL_TOKENS as usize)
            .saturating_mul(QK_HEADS as usize)
            .saturating_mul(KEY_DIM as usize)
            .saturating_mul(size_of::<u16>());
        let coeff_bytes = (TOTAL_TOKENS as usize)
            .saturating_mul(VALUE_HEADS as usize)
            .saturating_mul(16)
            .saturating_mul(size_of::<f32>());
        let decay_start_bytes = (TOTAL_TOKENS as usize)
            .saturating_mul(VALUE_HEADS as usize)
            .saturating_mul(size_of::<f32>());
        let out_bytes = (TOTAL_TOKENS as usize)
            .saturating_mul(VALUE_HEADS as usize)
            .saturating_mul(VALUE_DIM as usize)
            .saturating_mul(size_of::<u16>());
        let zeros = mem.allocated(256)?;
        device.zero_memory(&zeros)?;

        Ok(Self {
            qkv_rows: mem.uploaded(&qkv_bytes)?,
            token_gates: mem.uploaded(&gate_bytes)?,
            token_positions: mem.uploaded(&pos_bytes)?,
            norm_q: mem.allocated(normalized_head_bytes)?,
            norm_k: mem.allocated(normalized_head_bytes)?,
            residual_weights: mem.allocated(coeff_bytes)?,
            query_coefficients: mem.allocated(coeff_bytes)?,
            decays_to_chunk_end: mem.allocated(coeff_bytes)?,
            decays_since_chunk_start: mem.allocated(decay_start_bytes)?,
            outputs: mem.allocated(out_bytes)?,
            zeros,
            identity_chunks: mem.uploaded(&chunk_bytes)?,
            seq_slots: mem.allocated(size_of::<u32>())?,
            seq_starts: mem.allocated(size_of::<u32>())?,
            seq_counts: mem.allocated(size_of::<u32>())?,
            slot_fragments,
            fragment_addresses: mem.uploaded(&ptr_bytes)?,
        })
    }

    fn delta_rule_states(&self) -> Result<DeltaRuleStates, Box<dyn Error>> {
        let frags_per_slot = NonZeroU32::new((VALUE_HEADS * 2) + QK_HEADS).ok_or("non-zero")?;
        Ok(DeltaRuleStates {
            fragments: RecurrentStateFragments {
                addresses: *self.fragment_addresses,
                sequence_slot_count: NonZeroU32::new(2).ok_or("non-zero")?,
                fragments_per_sequence_slot: frags_per_slot,
                first_fragment: 0,
            },
            first_open_chunk_rows_fragment: VALUE_HEADS,
            first_open_chunk_keys_fragment: VALUE_HEADS * 2,
            value_head_count: NonZeroU32::new(VALUE_HEADS).ok_or("non-zero")?,
            query_key_head_count: NonZeroU32::new(QK_HEADS).ok_or("non-zero")?,
            key_dimension: NonZeroU32::new(KEY_DIM).ok_or("non-zero")?,
            value_dimension: NonZeroU32::new(VALUE_DIM).ok_or("non-zero")?,
        })
    }

    fn download_output_slice(
        &self,
        device: &CudaDevice,
        start_token: u32,
        seg_tokens: u32,
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        let mem = KernelCaseDeviceMemory { device };
        let row_bytes = (VALUE_HEADS as usize)
            .saturating_mul(VALUE_DIM as usize)
            .saturating_mul(size_of::<u16>());
        let all_bytes = mem.downloaded_bytes(&self.outputs)?;
        let start_byte = (start_token as usize).saturating_mul(row_bytes);
        let end_byte = start_byte.saturating_add((seg_tokens as usize).saturating_mul(row_bytes));
        Ok(all_bytes
            .get(start_byte..end_byte)
            .ok_or("output slice out of bounds")?
            .to_vec())
    }

    fn free(self, device: &CudaDevice) -> Result<(), Box<dyn Error>> {
        for alloc in self.slot_fragments {
            device.free_memory(alloc)?;
        }
        for alloc in [
            self.fragment_addresses,
            self.seq_counts,
            self.seq_starts,
            self.seq_slots,
            self.identity_chunks,
            self.zeros,
            self.outputs,
            self.decays_since_chunk_start,
            self.decays_to_chunk_end,
            self.query_coefficients,
            self.residual_weights,
            self.norm_k,
            self.norm_q,
            self.token_positions,
            self.token_gates,
            self.qkv_rows,
        ] {
            device.free_memory(alloc)?;
        }
        Ok(())
    }

    fn run_segment(
        &self,
        kernels: &KernelFamilies,
        stream: &CudaStream,
        SegmentLaunch {
            slot,
            start_token,
            seg_tokens,
            defer_state_update,
            f16_state,
        }: SegmentLaunch,
    ) -> Result<Vec<u8>, Box<dyn Error>> {
        let device = kernels.device();
        device.copy_to_device(&self.seq_slots, 0, &slot.to_le_bytes())?;
        device.copy_to_device(&self.seq_starts, 0, &start_token.to_le_bytes())?;
        device.copy_to_device(&self.seq_counts, 0, &seg_tokens.to_le_bytes())?;

        let total_tokens = NonZeroU32::new(TOTAL_TOKENS).ok_or("non-zero")?;
        let launch_tokens = if start_token == 0 && seg_tokens == 1 {
            NonZeroU32::MIN
        } else {
            total_tokens
        };
        let row_cols = NonZeroU32::new(ROW_COLUMNS).ok_or("non-zero")?;
        let sequences = SlottedSequences {
            token_starts: *self.seq_starts,
            token_counts: *self.seq_counts,
            sequence_slots: *self.seq_slots,
            sequence_count: NonZeroU32::MIN,
        };
        let states = self.delta_rule_states()?;
        let chunk_coefficients = DeltaRuleChunkCoefficients {
            residual_weights: *self.residual_weights,
            query_coefficients: *self.query_coefficients,
            decays_to_chunk_end: *self.decays_to_chunk_end,
            decays_since_chunk_start: *self.decays_since_chunk_start,
        };
        let chunk_count =
            NonZeroU32::new((start_token % 16).saturating_add(seg_tokens).div_ceil(16))
                .ok_or("non-zero")?;
        kernels
            .gated_delta_rule()
            .enqueue_normalize_delta_rule_heads_and_derive_chunk_coefficients_on_stream(
                device,
                stream,
                &NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
                    query_columns: TokenRowColumns {
                        rows: *self.qkv_rows,
                        row_column_count: row_cols,
                        first_column: 0,
                    },
                    first_key_column: QK_HEADS * KEY_DIM,
                    token_gates: *self.token_gates,
                    token_positions: *self.token_positions,
                    token_count: launch_tokens,
                    sequences,
                    chunks: SegmentChunks {
                        chunks: *self.identity_chunks,
                        chunk_count,
                    },
                    states,
                    normalization: DeltaRuleHeadNormalization {
                        epsilon: 1e-6,
                        query_scale: 0.25,
                    },
                    normalized_queries: *self.norm_q,
                    normalized_keys: *self.norm_k,
                    chunk_coefficients,
                    defer_state_update,
                },
            )?;
        let heads = GatedDeltaRuleHeads {
            token_inputs: DeltaRuleTokenInputs {
                queries: *self.norm_q,
                keys: *self.norm_k,
                values: TokenRowColumns {
                    rows: *self.qkv_rows,
                    row_column_count: row_cols,
                    first_column: 2 * QK_HEADS * KEY_DIM,
                },
                token_gates: *self.token_gates,
                token_positions: *self.token_positions,
                token_count: launch_tokens,
            },
            chunk_coefficients,
            sequences,
            states,
            mid_segment_snapshot_saves: MidSegmentSnapshotSaves {
                sequence_snapshot_starts: *self.zeros,
                sequence_snapshot_counts: *self.zeros,
                snapshot_token_counts_in_segment: *self.zeros,
                fragment_addresses: *self.zeros,
                snapshot_capacity: NonZeroU32::MIN,
            },
            outputs: *self.outputs,
            defer_state_update,
        };
        let launch = if f16_state {
            GatedDeltaRuleLaunch::GatedDeltaRuleHeadsF16State(heads)
        } else {
            GatedDeltaRuleLaunch::GatedDeltaRuleHeads(heads)
        };
        kernels
            .gated_delta_rule()
            .enqueue_on_stream(device, stream, &launch)?;
        stream.synchronize(device)?;

        self.download_output_slice(device, start_token, seg_tokens)
    }

    fn zero_states(&self, device: &CudaDevice) -> Result<(), Box<dyn Error>> {
        for alloc in &self.slot_fragments {
            device.zero_memory(alloc)?;
        }
        Ok(())
    }
}

#[test]
fn deferred_gated_delta_rule_heads_match_unbatched_across_chunk_boundaries() {
    let kernels = KernelFamilies::load(CudaDevice::open_only_visible().unwrap()).unwrap();
    let device = kernels.device();
    let stream = CudaStream::new(device).unwrap();
    let ws = GdnDeferredBoundaryWorkspace::allocate(device).unwrap();

    for f16_state in [false, true] {
        ws.zero_states(device).unwrap();
        let whole_out = ws
            .run_segment(
                &kernels,
                &stream,
                SegmentLaunch {
                    slot: 0,
                    start_token: 0,
                    seg_tokens: TOTAL_TOKENS,
                    defer_state_update: false,
                    f16_state,
                },
            )
            .unwrap();
        let mut split_out = ws
            .run_segment(
                &kernels,
                &stream,
                SegmentLaunch {
                    slot: 1,
                    start_token: 0,
                    seg_tokens: 16,
                    defer_state_update: false,
                    f16_state,
                },
            )
            .unwrap();
        split_out.extend(
            ws.run_segment(
                &kernels,
                &stream,
                SegmentLaunch {
                    slot: 1,
                    start_token: 16,
                    seg_tokens: TOTAL_TOKENS - 16,
                    defer_state_update: false,
                    f16_state,
                },
            )
            .unwrap(),
        );
        assert_eq!(
            whole_out, split_out,
            "non-deferred GDN prefill split across 16-token chunk boundary diverged (f16_state={f16_state})"
        );

        ws.zero_states(device).unwrap();
        let mut one_by_one_out = Vec::with_capacity(whole_out.len());
        for token_idx in 0..TOTAL_TOKENS {
            one_by_one_out.extend(
                ws.run_segment(
                    &kernels,
                    &stream,
                    SegmentLaunch {
                        slot: 0,
                        start_token: token_idx,
                        seg_tokens: 1,
                        defer_state_update: false,
                        f16_state,
                    },
                )
                .unwrap(),
            );
        }
        assert_eq!(
            whole_out, one_by_one_out,
            "non-deferred 1-token GDN decode diverged from multi-chunk prefill (f16_state={f16_state})"
        );

        for first_row in 11_u32..=15 {
            for verify_tokens in 1_u32..=4 {
                for accepted in 1_u32..=verify_tokens {
                    verify_boundary_case(
                        &kernels,
                        &stream,
                        &ws,
                        f16_state,
                        first_row,
                        verify_tokens,
                        accepted,
                    )
                    .unwrap();
                }
            }
        }
    }

    ws.free(device).unwrap();
    stream.destroy(device).unwrap();
    kernels.unload().unwrap().close().unwrap();
    assert!(CudaDevice::verify_only_visible_released().is_ok());
}
