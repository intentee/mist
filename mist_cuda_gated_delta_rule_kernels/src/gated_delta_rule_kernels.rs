use std::ffi::c_void;
use std::ptr;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;

use crate::causal_convolve_channels::CausalConvolveChannels;
use crate::commit_convolution_history::CommitConvolutionHistory;
use crate::convolution_states::ConvolutionStates;
use crate::convolve_channels_and_derive_token_gates::ConvolveChannelsAndDeriveTokenGates;
use crate::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use crate::delta_rule_decay_parameters::DeltaRuleDecayParameters;
use crate::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use crate::delta_rule_states::DeltaRuleStates;
use crate::delta_rule_token_gate_inputs::DeltaRuleTokenGateInputs;
use crate::delta_rule_token_inputs::DeltaRuleTokenInputs;
use crate::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use crate::derive_delta_rule_token_gates::DeriveDeltaRuleTokenGates;
use crate::gated_delta_rule_heads::GatedDeltaRuleHeads;
use crate::gated_delta_rule_kernel::GatedDeltaRuleKernel;
use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use crate::gated_delta_rule_launch::GatedDeltaRuleLaunch;
use crate::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use crate::recurrent_state_fragments::RecurrentStateFragments;
use crate::segment_chunks::SegmentChunks;
use crate::slotted_sequences::SlottedSequences;

#[derive(Debug)]
pub struct GatedDeltaRuleKernels {
    kernels: LoadedCudaKernelFamily<GatedDeltaRuleKernel>,
}

impl GatedDeltaRuleKernels {
    /// # Errors
    ///
    /// Returns the [`GatedDeltaRuleKernelsError`] of kernels that cannot be loaded.
    pub fn load(device: &CudaDevice) -> Result<Self, GatedDeltaRuleKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(GatedDeltaRuleKernelsError::KernelsNotLoaded)
    }

    /// # Errors
    ///
    /// Returns the [`GatedDeltaRuleKernelsError`] of channel blocks past the grid limit, of tokens and heads past `u32`, of a buffer too small for its inputs, channel kernels, sequences, states, outputs or gates, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn convolve_channels_and_derive_token_gates(
        &self,
        device: &CudaDevice,
        convolve_channels_and_derive_token_gates: &ConvolveChannelsAndDeriveTokenGates,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let fixed_shape = convolve_channels_and_derive_token_gates.fixed_launch_shape();
        let planned = convolve_channels_and_derive_token_gates.planned_launch(fixed_shape);

        convolve_channels_and_derive_token_gates
            .validate(fixed_shape)
            .and_then(|()| {
                self.launch_convolve_channels_and_derive_token_gates(
                    device,
                    None,
                    convolve_channels_and_derive_token_gates,
                    planned,
                )
            })
            .and_then(|()| {
                LoadedCudaKernelFamily::await_kernel(device, planned.kernel)
                    .map_err(GatedDeltaRuleKernelsError::KernelNotRun)
            })
    }

    /// # Errors
    ///
    /// Returns the [`GatedDeltaRuleKernelsError`] of chunk coefficients that do not read the convolution's outputs, sequences and gates, of query and key channels that do not lead the convolved channels, of blocks past the grid limit, of any invalid argument of the convolution, the gate derivation or the chunk coefficients, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a sequence of other than one new token.
    pub fn derive_delta_rule_inputs_of_one_new_token_per_sequence(
        &self,
        device: &CudaDevice,
        arguments: &DeriveDeltaRuleInputs,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let fixed_shape = arguments.fixed_launch_shape();
        let planned = arguments.planned_launch(fixed_shape);

        arguments
            .validate(fixed_shape)
            .and_then(|()| {
                self.launch_derive_delta_rule_inputs_of_one_new_token_per_sequence(
                    device, None, arguments, planned,
                )
            })
            .and_then(|()| {
                LoadedCudaKernelFamily::await_kernel(device, planned.kernel)
                    .map_err(GatedDeltaRuleKernelsError::KernelNotRun)
            })
    }

    /// Validates and queues deferred GDN convolution history commits across all `layer_count` layers on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`GatedDeltaRuleKernelsError`] on invalid buffers, geometry, or launch failure.
    pub fn enqueue_commit_convolution_history_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: &CommitConvolutionHistory,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let planned = arguments.planned_launch();
        arguments.validate().and_then(|()| {
            let &CommitConvolutionHistory {
                saved_inputs,
                sequences:
                    SlottedSequences {
                        token_starts,
                        token_counts,
                        sequence_slots,
                        sequence_count,
                    },
                token_count,
                sequence_slot_count,
                channel_count,
                kernel_size,
                recurrent_state_fragment_addresses,
                fragments_per_sequence_slot,
                layer_conv_fragments,
                layer_count,
                mut layer_input_stride_elements,
            } = arguments;
            let mut saved_inputs_pointer = saved_inputs.device_pointer;
            let mut token_starts_pointer = token_starts.device_pointer;
            let mut accepted_counts_pointer = token_counts.device_pointer;
            let mut sequence_slots_pointer = sequence_slots.device_pointer;
            let mut sequence_count_arg = sequence_count.get();
            let mut token_count_arg = token_count.get();
            let mut sequence_slot_count_arg = sequence_slot_count.get();
            let mut channel_count_arg = channel_count.get();
            let mut kernel_size_arg = kernel_size.get();
            let mut fragments_pointer = recurrent_state_fragment_addresses.device_pointer;
            let mut fragments_per_slot_arg = fragments_per_sequence_slot.get();
            let mut layer_fragments_pointer = layer_conv_fragments.device_pointer;
            let mut layer_count_arg = layer_count.get();

            self.launch_kernel(
                device,
                Some(stream),
                planned,
                &mut [
                    (&raw mut saved_inputs_pointer).cast(),
                    (&raw mut token_starts_pointer).cast(),
                    (&raw mut accepted_counts_pointer).cast(),
                    (&raw mut sequence_slots_pointer).cast(),
                    (&raw mut sequence_count_arg).cast(),
                    (&raw mut token_count_arg).cast(),
                    (&raw mut sequence_slot_count_arg).cast(),
                    (&raw mut channel_count_arg).cast(),
                    (&raw mut kernel_size_arg).cast(),
                    (&raw mut fragments_pointer).cast(),
                    (&raw mut fragments_per_slot_arg).cast(),
                    (&raw mut layer_fragments_pointer).cast(),
                    (&raw mut layer_count_arg).cast(),
                    (&raw mut layer_input_stride_elements).cast(),
                ],
            )
        })
    }

    /// Validates and queues channel convolution and token gate derivation on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`GatedDeltaRuleKernelsError`] on invalid buffers, geometry, or launch failure.
    pub fn enqueue_convolve_channels_and_derive_token_gates_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: &ConvolveChannelsAndDeriveTokenGates,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let fixed_shape = arguments.fixed_launch_shape();
        let planned = arguments.planned_launch(fixed_shape);

        arguments.validate(fixed_shape).and_then(|()| {
            self.launch_convolve_channels_and_derive_token_gates(
                device,
                Some(stream),
                arguments,
                planned,
            )
        })
    }

    /// Validates and queues the round's delta-rule inputs on `stream`.
    ///
    /// # Errors
    ///
    /// Returns the [`GatedDeltaRuleKernelsError`] of invalid arguments or of a kernel that cannot be launched.
    pub fn enqueue_delta_rule_inputs_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: &DeriveDeltaRuleInputs,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        if arguments.can_use_one_new_token_per_sequence_kernel() {
            let fixed_shape = arguments.fixed_launch_shape();
            let planned = arguments.planned_launch(fixed_shape);

            arguments.validate(fixed_shape).and_then(|()| {
                self.launch_derive_delta_rule_inputs_of_one_new_token_per_sequence(
                    device,
                    Some(stream),
                    arguments,
                    planned,
                )
            })
        } else {
            let conv_shape = arguments.convolution_and_token_gates.fixed_launch_shape();
            let conv_planned = arguments
                .convolution_and_token_gates
                .planned_launch(conv_shape);
            let coeff_planned = arguments
                .head_normalization_and_chunk_coefficients
                .planned_launch(
                    arguments
                        .head_normalization_and_chunk_coefficients
                        .fixed_launch_shape(),
                );

            arguments
                .convolution_and_token_gates
                .validate(conv_shape)
                .and_then(|()| {
                    arguments
                        .head_normalization_and_chunk_coefficients
                        .validate()
                })
                .and_then(|()| {
                    self.launch_convolve_channels_and_derive_token_gates(
                        device,
                        Some(stream),
                        &arguments.convolution_and_token_gates,
                        conv_planned,
                    )
                })
                .and_then(|()| {
                    self.launch_normalize_delta_rule_heads_and_derive_chunk_coefficients(
                        device,
                        Some(stream),
                        &arguments.head_normalization_and_chunk_coefficients,
                        coeff_planned,
                    )
                })
        }
    }

    /// Validates and queues head normalization and chunk-coefficient derivation on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`GatedDeltaRuleKernelsError`] on invalid buffers, geometry, or launch failure.
    pub fn enqueue_normalize_delta_rule_heads_and_derive_chunk_coefficients_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        arguments: &NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let planned = arguments.planned_launch(arguments.fixed_launch_shape());

        arguments.validate().and_then(|()| {
            self.launch_normalize_delta_rule_heads_and_derive_chunk_coefficients(
                device,
                Some(stream),
                arguments,
                planned,
            )
        })
    }

    /// Validates and queues a gated-delta-rule launch on `stream`.
    ///
    /// # Errors
    ///
    /// Returns the [`GatedDeltaRuleKernelsError`] of invalid arguments or of a kernel that cannot be launched.
    pub fn enqueue_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        launch: &GatedDeltaRuleLaunch,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let planned = launch.planned_launch(launch.fixed_launch_shape());

        launch
            .validate()
            .and_then(|()| self.launch_on_optional_stream(device, Some(stream), launch, planned))
    }

    /// # Errors
    ///
    /// Returns the [`GatedDeltaRuleKernelsError`] of a head shape the launch cannot take, of value heads that do not divide among the query-key heads, of a buffer too small for its tokens, heads, sequences or states, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a sequence's tokens or recurrent state fragments past their buffers.
    pub fn gated_delta_rule_heads(
        &self,
        device: &CudaDevice,
        gated_delta_rule_heads: &GatedDeltaRuleHeads,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &GatedDeltaRuleLaunch::GatedDeltaRuleHeads(*gated_delta_rule_heads),
        )
    }

    /// Queues a validated launch on the device's default stream.
    ///
    /// # Errors
    ///
    /// Returns the [`GatedDeltaRuleKernelsError`] of a kernel that cannot be launched.
    pub fn launch(
        &self,
        device: &CudaDevice,
        launch: &GatedDeltaRuleLaunch,
        planned: PlannedKernelLaunch<GatedDeltaRuleKernel>,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        self.launch_on_optional_stream(device, None, launch, planned)
    }

    /// # Errors
    ///
    /// Returns the [`GatedDeltaRuleKernelsError`] of a head shape the launch cannot take, of value heads that do not divide among the query-key heads, of a buffer too small for its tokens, heads, sequences, chunk coefficients or states, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a sequence's tokens past their buffers or a sequence of more chunks than the launch holds.
    pub fn normalize_delta_rule_heads_and_derive_chunk_coefficients(
        &self,
        device: &CudaDevice,
        normalize_delta_rule_heads_and_derive_chunk_coefficients: &NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let planned = normalize_delta_rule_heads_and_derive_chunk_coefficients.planned_launch(
            normalize_delta_rule_heads_and_derive_chunk_coefficients.fixed_launch_shape(),
        );

        normalize_delta_rule_heads_and_derive_chunk_coefficients
            .validate()
            .and_then(|()| {
                self.launch_normalize_delta_rule_heads_and_derive_chunk_coefficients(
                    device,
                    None,
                    normalize_delta_rule_heads_and_derive_chunk_coefficients,
                    planned,
                )
            })
            .and_then(|()| {
                LoadedCudaKernelFamily::await_kernel(device, planned.kernel)
                    .map_err(GatedDeltaRuleKernelsError::KernelNotRun)
            })
    }

    /// # Errors
    ///
    /// Returns the [`GatedDeltaRuleKernelsError`] of a module the driver does not unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), GatedDeltaRuleKernelsError> {
        self.kernels
            .unload(device)
            .map_err(GatedDeltaRuleKernelsError::KernelsNotUnloaded)
    }

    fn launch_convolve_channels_and_derive_token_gates(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        &ConvolveChannelsAndDeriveTokenGates {
            convolution:
                CausalConvolveChannels {
                    inputs,
                    channel_kernels,
                    token_count,
                    sequences:
                        SlottedSequences {
                            token_starts,
                            token_counts,
                            sequence_slots,
                            sequence_count,
                        },
                    token_chunks:
                        SegmentChunks {
                            chunks: token_chunks,
                            chunk_count: token_chunk_count,
                        },
                    states:
                        ConvolutionStates {
                            fragments:
                                RecurrentStateFragments {
                                    addresses,
                                    sequence_slot_count,
                                    fragments_per_sequence_slot,
                                    first_fragment,
                                },
                            channel_count,
                            kernel_size,
                        },
                    mid_segment_snapshot_saves,
                    outputs,
                    defer_state_update,
                },
            token_gates:
                token_gates @ DeriveDeltaRuleTokenGates {
                    gate_inputs:
                        DeltaRuleTokenGateInputs {
                            decay_inputs,
                            beta_inputs,
                        },
                    decay_parameters:
                        DeltaRuleDecayParameters {
                            decay_rates,
                            dt_biases,
                        },
                    value_head_count,
                    token_gates: token_gates_region,
                    ..
                },
        }: &ConvolveChannelsAndDeriveTokenGates,
        planned: PlannedKernelLaunch<GatedDeltaRuleKernel>,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let mut inputs_pointer = inputs.device_pointer;
        let mut channel_kernels_pointer = channel_kernels.device_pointer;
        let mut token_starts_pointer = token_starts.device_pointer;
        let mut token_counts_pointer = token_counts.device_pointer;
        let mut sequence_slots_pointer = sequence_slots.device_pointer;
        let mut sequence_count_argument = sequence_count.get();
        let mut token_chunks_pointer = token_chunks.device_pointer;
        let mut token_chunk_count_argument = token_chunk_count.get();
        let mut token_count_argument = token_count.get();
        let mut sequence_slot_count_argument = sequence_slot_count.get();
        let mut channel_count_argument = channel_count.get();
        let mut kernel_size_argument = kernel_size.get();
        let mut fragment_addresses_pointer = addresses.device_pointer;
        let mut fragments_per_sequence_slot_argument = fragments_per_sequence_slot.get();
        let mut first_fragment_argument = first_fragment;
        let mut mid_segment_snapshot_saves_argument = mid_segment_snapshot_saves.kernel_parameter();
        let mut outputs_pointer = outputs.device_pointer;
        let mut decay_inputs_pointer = decay_inputs.rows.device_pointer;
        let mut decay_input_token_row_column_count_argument = decay_inputs.row_column_count.get();
        let mut first_decay_input_column_argument = decay_inputs.first_column;
        let mut beta_inputs_pointer = beta_inputs.rows.device_pointer;
        let mut beta_input_token_row_column_count_argument = beta_inputs.row_column_count.get();
        let mut first_beta_input_column_argument = beta_inputs.first_column;
        let mut decay_rates_pointer = decay_rates.device_pointer;
        let mut dt_biases_pointer = dt_biases.device_pointer;
        let mut token_head_count_argument = token_gates.saturating_token_gate_count();
        let mut value_head_count_argument = value_head_count.get();
        let mut token_gates_pointer = token_gates_region.device_pointer;
        let mut defer_state_update_argument = u32::from(defer_state_update);

        self.launch_kernel(
            device,
            stream,
            planned,
            &mut [
                (&raw mut inputs_pointer).cast(),
                (&raw mut channel_kernels_pointer).cast(),
                (&raw mut token_starts_pointer).cast(),
                (&raw mut token_counts_pointer).cast(),
                (&raw mut sequence_slots_pointer).cast(),
                (&raw mut sequence_count_argument).cast(),
                (&raw mut token_chunks_pointer).cast(),
                (&raw mut token_chunk_count_argument).cast(),
                (&raw mut token_count_argument).cast(),
                (&raw mut sequence_slot_count_argument).cast(),
                (&raw mut channel_count_argument).cast(),
                (&raw mut kernel_size_argument).cast(),
                (&raw mut fragment_addresses_pointer).cast(),
                (&raw mut fragments_per_sequence_slot_argument).cast(),
                (&raw mut first_fragment_argument).cast(),
                (&raw mut mid_segment_snapshot_saves_argument).cast(),
                (&raw mut outputs_pointer).cast(),
                (&raw mut decay_inputs_pointer).cast(),
                (&raw mut decay_input_token_row_column_count_argument).cast(),
                (&raw mut first_decay_input_column_argument).cast(),
                (&raw mut beta_inputs_pointer).cast(),
                (&raw mut beta_input_token_row_column_count_argument).cast(),
                (&raw mut first_beta_input_column_argument).cast(),
                (&raw mut decay_rates_pointer).cast(),
                (&raw mut dt_biases_pointer).cast(),
                (&raw mut token_head_count_argument).cast(),
                (&raw mut value_head_count_argument).cast(),
                (&raw mut token_gates_pointer).cast(),
                (&raw mut defer_state_update_argument).cast(),
            ],
        )
    }

    fn launch_derive_delta_rule_inputs_of_one_new_token_per_sequence(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        &DeriveDeltaRuleInputs {
            convolution_and_token_gates:
                ConvolveChannelsAndDeriveTokenGates {
                    convolution,
                    token_gates,
                },
            head_normalization_and_chunk_coefficients: chunk_coefficients,
        }: &DeriveDeltaRuleInputs,
        planned: PlannedKernelLaunch<GatedDeltaRuleKernel>,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let convolution_fragments = convolution.states.fragments;
        let delta_rule_fragments = chunk_coefficients.states.fragments;
        let gate_inputs = token_gates.gate_inputs;
        let mut pointers = [
            convolution.inputs.device_pointer,
            convolution.channel_kernels.device_pointer,
            convolution.sequences.token_starts.device_pointer,
            convolution.sequences.token_counts.device_pointer,
            convolution.sequences.sequence_slots.device_pointer,
            convolution_fragments.addresses.device_pointer,
            convolution.outputs.device_pointer,
            gate_inputs.decay_inputs.rows.device_pointer,
            gate_inputs.beta_inputs.rows.device_pointer,
            token_gates.decay_parameters.decay_rates.device_pointer,
            token_gates.decay_parameters.dt_biases.device_pointer,
            token_gates.token_gates.device_pointer,
            chunk_coefficients.query_columns.rows.device_pointer,
            chunk_coefficients.token_positions.device_pointer,
            delta_rule_fragments.addresses.device_pointer,
            delta_rule_fragments.addresses.device_pointer,
            chunk_coefficients.normalized_queries.device_pointer,
            chunk_coefficients.normalized_keys.device_pointer,
            chunk_coefficients
                .chunk_coefficients
                .residual_weights
                .device_pointer,
            chunk_coefficients
                .chunk_coefficients
                .query_coefficients
                .device_pointer,
            chunk_coefficients
                .chunk_coefficients
                .decays_to_chunk_end
                .device_pointer,
            chunk_coefficients
                .chunk_coefficients
                .decays_since_chunk_start
                .device_pointer,
        ];
        let mut words = [
            convolution.sequences.sequence_count.get(),
            convolution.token_count.get(),
            convolution_fragments.sequence_slot_count.get(),
            convolution.states.channel_count.get(),
            convolution.states.kernel_size.get(),
            convolution_fragments.fragments_per_sequence_slot.get(),
            convolution_fragments.first_fragment,
            gate_inputs.decay_inputs.row_column_count.get(),
            gate_inputs.decay_inputs.first_column,
            gate_inputs.beta_inputs.row_column_count.get(),
            gate_inputs.beta_inputs.first_column,
            chunk_coefficients.query_columns.row_column_count.get(),
            chunk_coefficients.query_columns.first_column,
            chunk_coefficients.first_key_column,
            delta_rule_fragments.sequence_slot_count.get(),
            chunk_coefficients.states.query_key_head_count.get(),
            chunk_coefficients.states.value_head_count.get(),
            chunk_coefficients.states.key_dimension.get(),
            chunk_coefficients.states.value_dimension.get(),
            delta_rule_fragments.fragments_per_sequence_slot.get(),
            chunk_coefficients.states.first_open_chunk_rows_fragment,
            chunk_coefficients.states.first_open_chunk_keys_fragment,
        ];
        let mut normalization = [
            chunk_coefficients.normalization.epsilon,
            chunk_coefficients.normalization.query_scale,
        ];

        self.launch_kernel(
            device,
            stream,
            planned,
            &mut pointers
                .iter_mut()
                .map(|pointer| ptr::from_mut(pointer).cast())
                .chain(words.iter_mut().map(|word| ptr::from_mut(word).cast()))
                .chain(
                    normalization
                        .iter_mut()
                        .map(|value| ptr::from_mut(value).cast()),
                )
                .collect::<Vec<*mut c_void>>(),
        )
    }

    fn launch_gated_delta_rule_heads(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        &GatedDeltaRuleHeads {
            token_inputs:
                DeltaRuleTokenInputs {
                    queries,
                    keys,
                    values:
                        TokenRowColumns {
                            rows: values,
                            row_column_count: value_row_column_count,
                            first_column: first_value_column,
                        },
                    token_gates,
                    token_positions,
                    token_count,
                },
            chunk_coefficients:
                DeltaRuleChunkCoefficients {
                    residual_weights,
                    query_coefficients,
                    decays_to_chunk_end,
                    decays_since_chunk_start,
                },
            sequences:
                SlottedSequences {
                    token_starts,
                    token_counts,
                    sequence_slots,
                    ..
                },
            states:
                DeltaRuleStates {
                    fragments:
                        RecurrentStateFragments {
                            addresses,
                            sequence_slot_count,
                            fragments_per_sequence_slot,
                            first_fragment,
                        },
                    first_open_chunk_rows_fragment,
                    first_open_chunk_keys_fragment,
                    query_key_head_count,
                    key_dimension,
                    value_dimension,
                    ..
                },
            mid_segment_snapshot_saves,
            outputs,
            ..
        }: &GatedDeltaRuleHeads,
        planned: PlannedKernelLaunch<GatedDeltaRuleKernel>,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let mut input_pointers = [
            queries.device_pointer,
            keys.device_pointer,
            values.device_pointer,
        ];
        let mut value_columns = [value_row_column_count.get(), first_value_column];
        let mut coefficient_pointers = [
            token_gates.device_pointer,
            residual_weights.device_pointer,
            query_coefficients.device_pointer,
            decays_to_chunk_end.device_pointer,
            decays_since_chunk_start.device_pointer,
        ];
        let mut sequence_pointers = [
            token_positions.device_pointer,
            token_starts.device_pointer,
            token_counts.device_pointer,
            sequence_slots.device_pointer,
        ];
        let mut counts = [
            token_count.get(),
            sequence_slot_count.get(),
            query_key_head_count.get(),
            key_dimension.get(),
            value_dimension.get(),
        ];
        let mut fragment_addresses = [addresses.device_pointer, addresses.device_pointer];
        let mut fragment_counts = [
            fragments_per_sequence_slot.get(),
            first_fragment,
            first_open_chunk_rows_fragment,
            first_open_chunk_keys_fragment,
        ];
        let mut outputs_pointer = outputs.device_pointer;
        let [queries_pointer, keys_pointer, values_pointer] = &mut input_pointers;
        let [value_row_column_count_argument, first_value_column_argument] = &mut value_columns;
        let [
            token_gates_pointer,
            residual_weights_pointer,
            query_coefficients_pointer,
            decays_to_chunk_end_pointer,
            decays_since_chunk_start_pointer,
        ] = &mut coefficient_pointers;
        let [
            token_positions_pointer,
            token_starts_pointer,
            token_counts_pointer,
            sequence_slots_pointer,
        ] = &mut sequence_pointers;
        let [
            token_count_argument,
            sequence_slot_count_argument,
            query_key_head_count_argument,
            key_dimension_argument,
            value_dimension_argument,
        ] = &mut counts;
        let [value_head_fragments_pointer, chunk_key_fragments_pointer] = &mut fragment_addresses;
        let [
            fragments_per_sequence_slot_argument,
            first_value_head_fragment_argument,
            first_open_chunk_rows_fragment_argument,
            first_open_chunk_keys_fragment_argument,
        ] = &mut fragment_counts;

        let mut mid_segment_snapshot_saves_argument = mid_segment_snapshot_saves.kernel_parameter();
        let mut params = [
            ptr::from_mut(queries_pointer).cast(),
            ptr::from_mut(keys_pointer).cast(),
            ptr::from_mut(values_pointer).cast(),
            ptr::from_mut(value_row_column_count_argument).cast(),
            ptr::from_mut(first_value_column_argument).cast(),
            ptr::from_mut(token_gates_pointer).cast(),
            ptr::from_mut(residual_weights_pointer).cast(),
            ptr::from_mut(query_coefficients_pointer).cast(),
            ptr::from_mut(decays_to_chunk_end_pointer).cast(),
            ptr::from_mut(decays_since_chunk_start_pointer).cast(),
            ptr::from_mut(token_positions_pointer).cast(),
            ptr::from_mut(token_starts_pointer).cast(),
            ptr::from_mut(token_counts_pointer).cast(),
            ptr::from_mut(sequence_slots_pointer).cast(),
            ptr::from_mut(token_count_argument).cast(),
            ptr::from_mut(sequence_slot_count_argument).cast(),
            ptr::from_mut(query_key_head_count_argument).cast(),
            ptr::from_mut(key_dimension_argument).cast(),
            ptr::from_mut(value_dimension_argument).cast(),
            ptr::from_mut(value_head_fragments_pointer).cast(),
            ptr::from_mut(chunk_key_fragments_pointer).cast(),
            ptr::from_mut(fragments_per_sequence_slot_argument).cast(),
            ptr::from_mut(first_value_head_fragment_argument).cast(),
            ptr::from_mut(first_open_chunk_rows_fragment_argument).cast(),
            ptr::from_mut(first_open_chunk_keys_fragment_argument).cast(),
            (&raw mut mid_segment_snapshot_saves_argument).cast(),
            (&raw mut outputs_pointer).cast(),
        ];

        self.launch_kernel_with_optional_snapshot_parameter(device, stream, planned, &mut params)
    }

    fn launch_kernel(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        planned: PlannedKernelLaunch<GatedDeltaRuleKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        self.kernels
            .launch_on_optional_stream(device, stream, planned, kernel_parameters)
            .map_err(GatedDeltaRuleKernelsError::KernelNotRun)
    }

    fn launch_kernel_with_optional_snapshot_parameter(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        planned: PlannedKernelLaunch<GatedDeltaRuleKernel>,
        params: &mut [*mut c_void; 27],
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        if matches!(
            planned.kernel,
            GatedDeltaRuleKernel::GatedDeltaRuleHeads
                | GatedDeltaRuleKernel::GatedDeltaRuleHeadsF16State
        ) {
            self.launch_kernel(device, stream, planned, params)
        } else {
            let [.., snapshot_slot, output_slot] = params;
            *snapshot_slot = *output_slot;
            let [without_snapshot @ .., _] = params;
            self.launch_kernel(device, stream, planned, without_snapshot)
        }
    }

    fn launch_normalize_delta_rule_heads_and_derive_chunk_coefficients(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        &NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
            query_columns:
                TokenRowColumns {
                    rows: input_rows,
                    row_column_count,
                    first_column: first_query_column,
                },
            first_key_column,
            token_gates,
            token_positions,
            token_count,
            sequences:
                SlottedSequences {
                    token_starts,
                    token_counts,
                    sequence_slots,
                    sequence_count,
                },
            chunks:
                SegmentChunks {
                    chunks: delta_rule_chunks,
                    ..
                },
            states:
                DeltaRuleStates {
                    fragments:
                        RecurrentStateFragments {
                            addresses,
                            sequence_slot_count,
                            fragments_per_sequence_slot,
                            ..
                        },
                    first_open_chunk_rows_fragment,
                    first_open_chunk_keys_fragment,
                    value_head_count,
                    key_dimension,
                    value_dimension,
                    ..
                },
            normalization:
                DeltaRuleHeadNormalization {
                    epsilon,
                    query_scale,
                },
            normalized_queries,
            normalized_keys,
            chunk_coefficients:
                DeltaRuleChunkCoefficients {
                    residual_weights,
                    query_coefficients,
                    decays_to_chunk_end,
                    decays_since_chunk_start,
                },
            defer_state_update,
        }: &NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients,
        planned: PlannedKernelLaunch<GatedDeltaRuleKernel>,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut columns = [row_column_count.get(), first_query_column, first_key_column];
        let mut normalization_arguments = [epsilon, query_scale];
        let mut token_gates_pointer = token_gates.device_pointer;
        let mut token_positions_pointer = token_positions.device_pointer;
        let mut token_starts_pointer = token_starts.device_pointer;
        let mut token_counts_pointer = token_counts.device_pointer;
        let mut sequence_slots_pointer = sequence_slots.device_pointer;
        let mut delta_rule_chunks_pointer = delta_rule_chunks.device_pointer;
        let mut counts = [
            token_count.get(),
            sequence_count.get(),
            sequence_slot_count.get(),
            value_head_count.get(),
            key_dimension.get(),
            value_dimension.get(),
        ];
        let mut fragment_addresses = [addresses.device_pointer, addresses.device_pointer];
        let mut fragment_counts = [
            fragments_per_sequence_slot.get(),
            first_open_chunk_rows_fragment,
            first_open_chunk_keys_fragment,
        ];
        let mut output_pointers = [
            normalized_queries.device_pointer,
            normalized_keys.device_pointer,
            residual_weights.device_pointer,
            query_coefficients.device_pointer,
            decays_to_chunk_end.device_pointer,
            decays_since_chunk_start.device_pointer,
        ];
        let [
            row_column_count_argument,
            first_query_column_argument,
            first_key_column_argument,
        ] = &mut columns;
        let [epsilon_argument, query_scale_argument] = &mut normalization_arguments;
        let [
            token_count_argument,
            sequence_count_argument,
            sequence_slot_count_argument,
            value_head_count_argument,
            key_dimension_argument,
            value_dimension_argument,
        ] = &mut counts;
        let [open_chunk_fragments_pointer, chunk_key_fragments_pointer] = &mut fragment_addresses;
        let [
            fragments_per_sequence_slot_argument,
            first_open_chunk_rows_fragment_argument,
            first_open_chunk_keys_fragment_argument,
        ] = &mut fragment_counts;
        let [
            normalized_queries_pointer,
            normalized_keys_pointer,
            residual_weights_pointer,
            query_coefficients_pointer,
            decays_to_chunk_end_pointer,
            decays_since_chunk_start_pointer,
        ] = &mut output_pointers;

        let prefix: [*mut c_void; 11] = [
            (&raw mut input_rows_pointer).cast(),
            ptr::from_mut(row_column_count_argument).cast(),
            ptr::from_mut(first_query_column_argument).cast(),
            ptr::from_mut(first_key_column_argument).cast(),
            ptr::from_mut(epsilon_argument).cast(),
            ptr::from_mut(query_scale_argument).cast(),
            (&raw mut token_gates_pointer).cast(),
            (&raw mut token_positions_pointer).cast(),
            (&raw mut token_starts_pointer).cast(),
            (&raw mut token_counts_pointer).cast(),
            (&raw mut sequence_slots_pointer).cast(),
        ];
        let suffix: [*mut c_void; 17] = [
            ptr::from_mut(token_count_argument).cast(),
            ptr::from_mut(sequence_count_argument).cast(),
            ptr::from_mut(sequence_slot_count_argument).cast(),
            ptr::from_mut(value_head_count_argument).cast(),
            ptr::from_mut(key_dimension_argument).cast(),
            ptr::from_mut(value_dimension_argument).cast(),
            ptr::from_mut(open_chunk_fragments_pointer).cast(),
            ptr::from_mut(chunk_key_fragments_pointer).cast(),
            ptr::from_mut(fragments_per_sequence_slot_argument).cast(),
            ptr::from_mut(first_open_chunk_rows_fragment_argument).cast(),
            ptr::from_mut(first_open_chunk_keys_fragment_argument).cast(),
            ptr::from_mut(normalized_queries_pointer).cast(),
            ptr::from_mut(normalized_keys_pointer).cast(),
            ptr::from_mut(residual_weights_pointer).cast(),
            ptr::from_mut(query_coefficients_pointer).cast(),
            ptr::from_mut(decays_to_chunk_end_pointer).cast(),
            ptr::from_mut(decays_since_chunk_start_pointer).cast(),
        ];
        let mut params = Vec::with_capacity(if defer_state_update { 28 } else { 29 });
        params.extend_from_slice(&prefix);
        if !defer_state_update {
            params.push((&raw mut delta_rule_chunks_pointer).cast());
        }
        params.extend_from_slice(&suffix);

        self.launch_kernel(device, stream, planned, &mut params)
    }

    fn launch_on_optional_stream(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        launch: &GatedDeltaRuleLaunch,
        planned: PlannedKernelLaunch<GatedDeltaRuleKernel>,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        match *launch {
            GatedDeltaRuleLaunch::GatedDeltaRuleHeads(arguments)
            | GatedDeltaRuleLaunch::GatedDeltaRuleHeadsF16State(arguments) => {
                self.launch_gated_delta_rule_heads(device, stream, &arguments, planned)
            }
        }
    }

    fn validate_then_launch_and_await(
        &self,
        device: &CudaDevice,
        launch: &GatedDeltaRuleLaunch,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let planned = launch.planned_launch(launch.fixed_launch_shape());

        launch
            .validate()
            .and_then(|()| self.launch(device, launch, planned))
            .and_then(|()| {
                LoadedCudaKernelFamily::await_kernel(device, planned.kernel)
                    .map_err(GatedDeltaRuleKernelsError::KernelNotRun)
            })
    }
}
