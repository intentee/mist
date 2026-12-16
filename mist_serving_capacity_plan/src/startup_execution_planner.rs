use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::num::NonZeroU128;

use mist_device_profile::hardware_capabilities::HardwareCapabilities;

use crate::capacity_plan_error::CapacityPlanError;
use crate::embedding_placement::EmbeddingPlacement;
use crate::serving_sla_contract::ServingSlaContract;
use crate::startup_execution_plan::StartupExecutionPlan;
use crate::startup_execution_profile::StartupExecutionProfile;
use crate::weight_compression::WeightCompression;

const NANOS_PER_SECOND: u128 = 1_000_000_000;
const SUSTAINED_BANDWIDTH_NUMERATOR: u128 = 85;
const SUSTAINED_BANDWIDTH_DENOMINATOR: NonZeroU128 = NonZeroU128::MIN.saturating_add(99);

#[derive(Clone, Copy)]
struct PlacementCandidate {
    embedding_placement: EmbeddingPlacement,
    weight_compression: WeightCompression,
}

#[derive(Clone, Copy)]
struct CandidateEvaluation {
    plan: StartupExecutionPlan,
    meets_host_memory: bool,
    meets_speed_sla: bool,
    meets_memory_sla: bool,
}

#[derive(Clone, Copy)]
struct MemoryEvaluation {
    device_weights_bytes: u64,
    required_host_pinned_bytes: u64,
    kv_page_count: NonZeroU32,
    max_kv_pages_per_sequence: NonZeroU64,
    served_context_tokens: u64,
    max_prompt_tokens: u64,
    guaranteed_unshared_tokens_per_slot: u64,
    meets_host_memory: bool,
}

/// Deterministic startup optimizer mapping `--active-slots N` to a lossless execution plan or failing fast.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StartupExecutionPlanner {
    profile: StartupExecutionProfile,
    sla: ServingSlaContract,
}

impl StartupExecutionPlanner {
    const PLACEMENT_CANDIDATES: [PlacementCandidate; 4] = [
        PlacementCandidate {
            embedding_placement: EmbeddingPlacement::Device,
            weight_compression: WeightCompression::None,
        },
        PlacementCandidate {
            embedding_placement: EmbeddingPlacement::MappedPinnedHost,
            weight_compression: WeightCompression::None,
        },
        PlacementCandidate {
            embedding_placement: EmbeddingPlacement::Device,
            weight_compression: WeightCompression::Dfloat11StaticBf16,
        },
        PlacementCandidate {
            embedding_placement: EmbeddingPlacement::MappedPinnedHost,
            weight_compression: WeightCompression::Dfloat11StaticBf16,
        },
    ];

    /// Creates a deterministic startup planner for `profile` subject to `sla`.
    #[must_use]
    pub const fn new(profile: StartupExecutionProfile, sla: ServingSlaContract) -> Self {
        Self { profile, sla }
    }

    /// Solves the optimal lossless placement for `requested_active_slots` on `hardware`.
    ///
    /// # Errors
    ///
    /// Returns [`CapacityPlanError::ActiveSlotsBelowSpeedSla`] or
    /// [`CapacityPlanError::ActiveSlotsViolateMemorySla`] when no lossless placement satisfies the SLA.
    pub fn plan(
        &self,
        requested_active_slots: NonZeroU32,
        hardware: &HardwareCapabilities,
    ) -> Result<StartupExecutionPlan, CapacityPlanError> {
        if let Some(selected) = self.select_feasible(requested_active_slots, hardware) {
            return Ok(selected);
        }

        let max_feasible_active_slots =
            self.max_feasible_slots(requested_active_slots.get(), hardware);

        let mut best_speed_mtok: u64 = 0;
        let mut best_unshared_tokens: u64 = 0;
        let mut best_served_context: u64 = 0;
        let mut best_max_prompt: u64 = 0;
        let mut any_memory_fit = false;
        let mut any_speed_feasible = false;

        for candidate in Self::PLACEMENT_CANDIDATES {
            if let Some(eval) = self.evaluate_candidate(requested_active_slots, hardware, candidate)
            {
                any_memory_fit = true;
                best_speed_mtok =
                    best_speed_mtok.max(eval.plan.predicted_decode_millitokens_per_second_per_slot);
                if eval.meets_speed_sla {
                    any_speed_feasible = true;
                }
                if eval.meets_host_memory {
                    best_unshared_tokens =
                        best_unshared_tokens.max(eval.plan.guaranteed_unshared_tokens_per_slot);
                    best_served_context = best_served_context.max(eval.plan.served_context_tokens);
                    best_max_prompt = best_max_prompt.max(eval.plan.max_prompt_tokens);
                }
            }
        }

        if any_memory_fit && !any_speed_feasible {
            return Err(CapacityPlanError::ActiveSlotsBelowSpeedSla {
                served_model_id: self.profile.served_model_id,
                requested_active_slots: requested_active_slots.get(),
                predicted_decode_millitokens_per_second_per_slot: best_speed_mtok,
                required_decode_millitokens_per_second_per_slot: self
                    .sla
                    .min_decode_millitokens_per_second_per_slot,
                max_feasible_active_slots,
            });
        }

        Err(CapacityPlanError::ActiveSlotsViolateMemorySla {
            served_model_id: self.profile.served_model_id,
            requested_active_slots: requested_active_slots.get(),
            guaranteed_unshared_tokens_per_slot: best_unshared_tokens,
            required_guaranteed_unshared_tokens_per_slot: self
                .sla
                .min_guaranteed_unshared_tokens_per_slot,
            served_context_tokens: best_served_context,
            required_served_context_tokens: self.sla.min_served_context_tokens,
            max_prompt_tokens: best_max_prompt,
            required_max_prompt_tokens: self.sla.required_max_prompt_tokens,
            max_feasible_active_slots,
        })
    }

    /// Solves the optimal lossless placement for `requested_active_slots`, or picks the largest
    /// SLA-compliant active slot count when `requested_active_slots` is `None`.
    ///
    /// # Errors
    ///
    /// Returns [`CapacityPlanError::ActiveSlotsBelowSpeedSla`] or
    /// [`CapacityPlanError::ActiveSlotsViolateMemorySla`] when no lossless placement satisfies the SLA.
    pub fn plan_for_requested_or_max_active_slots(
        &self,
        requested_active_slots: Option<NonZeroU32>,
        hardware: &HardwareCapabilities,
    ) -> Result<StartupExecutionPlan, CapacityPlanError> {
        if let Some(requested) = requested_active_slots {
            return self.plan(requested, hardware);
        }
        let mut best: Option<StartupExecutionPlan> = None;
        for offset in 0_u32..256 {
            let nonzero = NonZeroU32::MIN.saturating_add(offset);
            if let Some(selected) = self.select_feasible(nonzero, hardware) {
                best = Some(selected);
            } else {
                break;
            }
        }
        best.map_or_else(|| self.plan(NonZeroU32::MIN, hardware), Ok)
    }

    fn evaluate_candidate(
        &self,
        active_slots: NonZeroU32,
        hardware: &HardwareCapabilities,
        candidate: PlacementCandidate,
    ) -> Option<CandidateEvaluation> {
        let ServingSlaContract {
            min_decode_millitokens_per_second_per_slot,
            min_served_context_tokens,
            required_max_prompt_tokens,
            min_guaranteed_unshared_tokens_per_slot,
            ..
        } = self.sla;
        let memory = self.evaluate_memory(active_slots, hardware, candidate)?;
        let predicted_decode_millitokens_per_second_per_slot = self
            .predict_decode_millitokens_per_second_per_slot(
                active_slots,
                hardware.device_memory_bandwidth_bytes_per_second,
                candidate,
            );

        let meets_speed_sla = predicted_decode_millitokens_per_second_per_slot
            >= min_decode_millitokens_per_second_per_slot;
        let meets_memory_sla = memory.meets_host_memory
            && memory.served_context_tokens >= min_served_context_tokens
            && memory.max_prompt_tokens >= required_max_prompt_tokens
            && memory.guaranteed_unshared_tokens_per_slot
                >= min_guaranteed_unshared_tokens_per_slot;

        Some(CandidateEvaluation {
            plan: StartupExecutionPlan {
                active_slots,
                embedding_placement: candidate.embedding_placement,
                weight_compression: candidate.weight_compression,
                kv_page_count: memory.kv_page_count,
                served_context_tokens: memory.served_context_tokens,
                max_prompt_tokens: memory.max_prompt_tokens,
                guaranteed_unshared_tokens_per_slot: memory.guaranteed_unshared_tokens_per_slot,
                predicted_decode_millitokens_per_second_per_slot,
                mtp_draft_kv_window_tokens: self.profile.mtp_draft_kv_window_tokens,
                required_host_pinned_bytes: memory.required_host_pinned_bytes,
                device_weights_bytes: memory.device_weights_bytes,
                max_kv_pages_per_sequence: memory.max_kv_pages_per_sequence,
            },
            meets_host_memory: memory.meets_host_memory,
            meets_speed_sla,
            meets_memory_sla,
        })
    }

    fn evaluate_memory(
        &self,
        active_slots: NonZeroU32,
        &HardwareCapabilities {
            device_memory_budget_bytes,
            host_pinned_memory_budget_bytes,
            host_available_memory_bytes,
            ..
        }: &HardwareCapabilities,
        PlacementCandidate {
            embedding_placement,
            weight_compression,
        }: PlacementCandidate,
    ) -> Option<MemoryEvaluation> {
        let StartupExecutionProfile {
            declared_context_tokens,
            tokens_per_kv_page,
            bytes_per_kv_page,
            kv_pages_per_recurrent_state,
            bytes_per_active_slot,
            base_device_weights_bytes,
            embed_tokens_bytes,
            dfloat11_net_device_memory_savings_bytes,
            base_host_pinned_bytes,
            workspace_and_graph_base_bytes,
            workspace_bytes_per_active_slot,
            ..
        } = self.profile;
        let slots_nz = NonZeroU64::from(active_slots);
        let slots_u64 = slots_nz.get();
        let embed_offload_bytes = match embedding_placement {
            EmbeddingPlacement::Device => 0_u64,
            EmbeddingPlacement::MappedPinnedHost => embed_tokens_bytes,
        };
        let dfloat11_savings = match weight_compression {
            WeightCompression::None => 0_u64,
            WeightCompression::Dfloat11StaticBf16 => dfloat11_net_device_memory_savings_bytes,
        };

        let device_weights_bytes = base_device_weights_bytes
            .saturating_sub(embed_offload_bytes)
            .saturating_sub(dfloat11_savings);
        let required_host_pinned_bytes = base_host_pinned_bytes.saturating_add(embed_offload_bytes);
        let workspace_and_graphs_bytes = workspace_and_graph_base_bytes
            .saturating_add(workspace_bytes_per_active_slot.saturating_mul(slots_u64));
        let active_slots_bytes = bytes_per_active_slot.saturating_mul(slots_u64.saturating_add(1));
        let fixed_device_bytes = device_weights_bytes
            .saturating_add(workspace_and_graphs_bytes)
            .saturating_add(active_slots_bytes);
        let remaining_kv_bytes = device_memory_budget_bytes.checked_sub(fixed_device_bytes)?;
        let kv_page_count_u64 = remaining_kv_bytes / bytes_per_kv_page;

        let one_request_kv_pages = kv_page_count_u64.saturating_sub(kv_pages_per_recurrent_state);
        let declared_pages = declared_context_tokens.div_ceil(tokens_per_kv_page.get());
        let max_kv_pages_per_sequence = NonZeroU64::new(one_request_kv_pages.min(declared_pages))?;
        let kv_page_count = NonZeroU32::MIN
            .saturating_add(u32::try_from(kv_page_count_u64.saturating_sub(1)).unwrap_or(u32::MAX));
        let served_context_tokens = declared_context_tokens.min(
            max_kv_pages_per_sequence
                .get()
                .saturating_mul(tokens_per_kv_page.get()),
        );
        let max_prompt_tokens = served_context_tokens.saturating_sub(tokens_per_kv_page.get());
        let net_kv_pages = kv_page_count_u64
            .saturating_sub(slots_u64.saturating_mul(kv_pages_per_recurrent_state));
        let guaranteed_unshared_tokens_per_slot =
            (net_kv_pages / slots_nz).saturating_mul(tokens_per_kv_page.get());
        let meets_host_memory = required_host_pinned_bytes <= host_pinned_memory_budget_bytes
            && required_host_pinned_bytes <= host_available_memory_bytes;

        Some(MemoryEvaluation {
            device_weights_bytes,
            required_host_pinned_bytes,
            kv_page_count,
            max_kv_pages_per_sequence,
            served_context_tokens,
            max_prompt_tokens,
            guaranteed_unshared_tokens_per_slot,
            meets_host_memory,
        })
    }

    fn max_feasible_slots(&self, upper_exclusive: u32, hardware: &HardwareCapabilities) -> u32 {
        let mut best: u32 = 0;
        for offset in 0..upper_exclusive.saturating_sub(1) {
            let nonzero = NonZeroU32::MIN.saturating_add(offset);
            if self.select_feasible(nonzero, hardware).is_some() {
                best = nonzero.get();
            }
        }
        best
    }

    fn predict_decode_millitokens_per_second_per_slot(
        &self,
        active_slots: NonZeroU32,
        memory_bandwidth_bytes_per_second: NonZeroU64,
        PlacementCandidate {
            embedding_placement,
            weight_compression,
        }: PlacementCandidate,
    ) -> u64 {
        let StartupExecutionProfile {
            steady_state_weight_bytes_read_per_step,
            steady_state_kv_bytes_read_per_slot_per_step,
            steady_state_fixed_launch_overhead_nanoseconds_per_step,
            steady_state_compute_nanoseconds_per_slot_per_step,
            dfloat11_decode_step_overhead_nanoseconds,
            mapped_pinned_host_embedding_step_overhead_nanoseconds,
            expected_accepted_millitokens_per_step,
            ..
        } = self.profile;
        let slots_u128 = u128::from(active_slots.get());
        let effective_bw = NonZeroU128::MIN.saturating_add(
            (u128::from(memory_bandwidth_bytes_per_second.get())
                .saturating_mul(SUSTAINED_BANDWIDTH_NUMERATOR)
                / SUSTAINED_BANDWIDTH_DENOMINATOR)
                .saturating_sub(1),
        );
        let total_step_bytes = u128::from(steady_state_weight_bytes_read_per_step).saturating_add(
            u128::from(steady_state_kv_bytes_read_per_slot_per_step).saturating_mul(slots_u128),
        );
        let memory_nanos = total_step_bytes.saturating_mul(NANOS_PER_SECOND) / effective_bw;
        let dfloat11_nanos = match weight_compression {
            WeightCompression::None => 0_u64,
            WeightCompression::Dfloat11StaticBf16 => dfloat11_decode_step_overhead_nanoseconds,
        };
        let embed_nanos = match embedding_placement {
            EmbeddingPlacement::Device => 0_u64,
            EmbeddingPlacement::MappedPinnedHost => {
                mapped_pinned_host_embedding_step_overhead_nanoseconds
            }
        };
        let compute_nanos = u128::from(steady_state_fixed_launch_overhead_nanoseconds_per_step)
            .saturating_add(
                u128::from(steady_state_compute_nanoseconds_per_slot_per_step)
                    .saturating_mul(slots_u128),
            )
            .saturating_add(u128::from(dfloat11_nanos))
            .saturating_add(u128::from(embed_nanos));
        let step_nanos = NonZeroU128::MIN
            .saturating_add(memory_nanos.saturating_add(compute_nanos).saturating_sub(1));
        u64::try_from(
            u128::from(expected_accepted_millitokens_per_step).saturating_mul(NANOS_PER_SECOND)
                / step_nanos,
        )
        .unwrap_or(u64::MAX)
    }

    fn select_feasible(
        &self,
        active_slots: NonZeroU32,
        hardware: &HardwareCapabilities,
    ) -> Option<StartupExecutionPlan> {
        let mut best_by_kv: Option<StartupExecutionPlan> = None;

        for candidate in Self::PLACEMENT_CANDIDATES {
            let Some(eval) = self.evaluate_candidate(active_slots, hardware, candidate) else {
                continue;
            };
            if !(eval.meets_speed_sla && eval.meets_memory_sla) {
                continue;
            }
            if eval.plan.guaranteed_unshared_tokens_per_slot >= self.sla.required_max_prompt_tokens
                && eval.plan.served_context_tokens
                    >= self
                        .sla
                        .target_served_context_tokens
                        .min(self.profile.declared_context_tokens)
            {
                return Some(eval.plan);
            }
            let replace =
                best_by_kv.is_none_or(|StartupExecutionPlan { kv_page_count, .. }| {
                    eval.plan.kv_page_count.get() > kv_page_count.get()
                });
            if replace {
                best_by_kv = Some(eval.plan);
            }
        }

        best_by_kv
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::num::NonZeroU64;

    use mist_device_profile::hardware_capabilities::HardwareCapabilities;

    use crate::capacity_plan_error::CapacityPlanError;
    use crate::embedding_placement::EmbeddingPlacement;
    use crate::serving_sla_contract::ServingSlaContract;
    use crate::startup_execution_planner::StartupExecutionPlanner;
    use crate::startup_execution_profile::StartupExecutionProfile;
    use crate::weight_compression::WeightCompression;

    fn rtx_5090_hardware() -> HardwareCapabilities {
        HardwareCapabilities {
            device_memory_budget_bytes: 32_749_125_632,
            host_pinned_memory_budget_bytes: 23_622_320_128,
            host_total_memory_bytes: 32_212_254_720,
            host_available_memory_bytes: 28_000_000_000,
            device_multiprocessor_count: NonZeroU32::MIN.saturating_add(169),
            device_memory_bandwidth_bytes_per_second: NonZeroU64::MIN
                .saturating_add(1_792_127_999_999),
            device_l2_cache_bytes: 96 * 1024 * 1024,
        }
    }

    fn qwen4_rtx5090_profile() -> StartupExecutionProfile {
        StartupExecutionProfile {
            served_model_id: "qwen4-35b-a3b-nvfp4",
            declared_context_tokens: 262_144,
            tokens_per_kv_page: NonZeroU64::MIN.saturating_add(63),
            bytes_per_kv_page: NonZeroU64::MIN.saturating_add(1_351_679),
            kv_pages_per_recurrent_state: 26,
            bytes_per_active_slot: 49_850_000,
            base_device_weights_bytes: 24_570_000_000,
            embed_tokens_bytes: 1_017_118_720,
            dfloat11_net_device_memory_savings_bytes: 1_420_000_000,
            base_host_pinned_bytes: 20_760_000_000,
            workspace_and_graph_base_bytes: 440_000_000,
            workspace_bytes_per_active_slot: 7_000_000,
            mtp_draft_kv_window_tokens: 2_048,
            steady_state_weight_bytes_read_per_step: 19_500_000_000,
            steady_state_kv_bytes_read_per_slot_per_step: 32_000_000,
            steady_state_fixed_launch_overhead_nanoseconds_per_step: 3_500_000,
            steady_state_compute_nanoseconds_per_slot_per_step: 400_000,
            dfloat11_decode_step_overhead_nanoseconds: 450_000,
            mapped_pinned_host_embedding_step_overhead_nanoseconds: 120_000,
            expected_accepted_millitokens_per_step: 3_600,
        }
    }

    #[test]
    fn selects_uncompressed_device_resident_at_16_slots_and_dfloat11_host_embed_at_32_slots() {
        let hw = rtx_5090_hardware();
        let planner = StartupExecutionPlanner::new(
            qwen4_rtx5090_profile(),
            ServingSlaContract::qwen4_interactive(),
        );

        let plan_16 = planner
            .plan_for_requested_or_max_active_slots(NonZeroU32::new(16), &hw)
            .unwrap();
        assert_eq!(plan_16.embedding_placement, EmbeddingPlacement::Device);
        assert_eq!(plan_16.weight_compression, WeightCompression::None);
        assert!(plan_16.served_context_tokens >= 65_536);
        assert!(plan_16.predicted_decode_millitokens_per_second_per_slot >= 100_000);

        let plan_32 = planner
            .plan(NonZeroU32::MIN.saturating_add(31), &hw)
            .unwrap();
        assert_eq!(
            plan_32.embedding_placement,
            EmbeddingPlacement::MappedPinnedHost
        );
        assert_eq!(
            plan_32.weight_compression,
            WeightCompression::Dfloat11StaticBf16
        );
        assert!(plan_32.served_context_tokens >= 65_536);
        assert!(plan_32.max_prompt_tokens >= 16_384);
        assert!(plan_32.guaranteed_unshared_tokens_per_slot >= 10_000);
        assert!(plan_32.predicted_decode_millitokens_per_second_per_slot >= 100_000);

        let plan_auto = planner
            .plan_for_requested_or_max_active_slots(None, &hw)
            .unwrap();
        assert!(plan_auto.active_slots.get() >= 32);
        assert!(plan_auto.predicted_decode_millitokens_per_second_per_slot >= 100_000);
    }

    #[test]
    fn rejects_unachievable_active_slots_for_speed_and_memory_slas() {
        let hw = rtx_5090_hardware();
        let planner = StartupExecutionPlanner::new(
            qwen4_rtx5090_profile(),
            ServingSlaContract::qwen4_interactive(),
        );

        let speed_err = planner.plan(NonZeroU32::MIN.saturating_add(63), &hw);
        assert!(matches!(
            speed_err,
            Err(CapacityPlanError::ActiveSlotsBelowSpeedSla {
                requested_active_slots: 64,
                max_feasible_active_slots,
                ..
            }) if (32..64).contains(&max_feasible_active_slots)
        ));

        let tight_vram_hw = HardwareCapabilities {
            device_memory_budget_bytes: 27_000_000_000,
            ..hw
        };
        let memory_err = planner.plan(NonZeroU32::MIN.saturating_add(31), &tight_vram_hw);
        assert!(matches!(
            memory_err,
            Err(CapacityPlanError::ActiveSlotsViolateMemorySla {
                requested_active_slots: 32,
                max_feasible_active_slots,
                ..
            }) if max_feasible_active_slots < 32
        ));

        let tiny_vram_hw = HardwareCapabilities {
            device_memory_budget_bytes: 1_000_000_000,
            ..hw
        };
        assert!(matches!(
            planner.plan_for_requested_or_max_active_slots(None, &tiny_vram_hw),
            Err(CapacityPlanError::ActiveSlotsViolateMemorySla {
                max_feasible_active_slots: 0,
                ..
            })
        ));

        let barely_vram_hw = HardwareCapabilities {
            device_memory_budget_bytes: 22_700_000_000,
            ..hw
        };
        assert!(matches!(
            planner.plan(NonZeroU32::MIN, &barely_vram_hw),
            Err(CapacityPlanError::ActiveSlotsViolateMemorySla {
                max_feasible_active_slots: 0,
                ..
            })
        ));

        let tight_host_hw = HardwareCapabilities {
            host_available_memory_bytes: 1_000_000_000,
            ..hw
        };
        assert!(matches!(
            planner.plan(NonZeroU32::MIN.saturating_add(31), &tight_host_hw),
            Err(CapacityPlanError::ActiveSlotsViolateMemorySla { .. })
        ));

        let smaller_dfloat_profile = StartupExecutionProfile {
            dfloat11_net_device_memory_savings_bytes: 900_000_000,
            ..qwen4_rtx5090_profile()
        };
        let smaller_planner = StartupExecutionPlanner::new(
            smaller_dfloat_profile,
            ServingSlaContract::qwen4_interactive(),
        );
        let plan_32_smaller = smaller_planner
            .plan(NonZeroU32::MIN.saturating_add(31), &hw)
            .unwrap();
        assert_eq!(
            plan_32_smaller.weight_compression,
            WeightCompression::Dfloat11StaticBf16
        );
    }
}
