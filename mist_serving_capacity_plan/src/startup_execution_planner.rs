use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::num::NonZeroU128;

use mist_device_profile::hardware_capabilities::HardwareCapabilities;

use crate::capacity_plan_error::CapacityPlanError;
use crate::embedding_placement::EmbeddingPlacement;
use crate::serving_sla_contract::ServingSlaContract;
use crate::sla_compliance_warning::SlaComplianceWarning;
use crate::startup_execution_plan::StartupExecutionPlan;
use crate::startup_execution_profile::StartupExecutionProfile;
use crate::weight_compression::WeightCompression;

const NANOS_PER_SECOND: u128 = 1_000_000_000;
const SUSTAINED_BANDWIDTH_NUMERATOR: u128 = 85;
const SUSTAINED_BANDWIDTH_DENOMINATOR: NonZeroU128 = NonZeroU128::MIN.saturating_add(99);

#[derive(Clone, Copy)]
struct CandidateEvaluation {
    plan: StartupExecutionPlan,
    physically_feasible: bool,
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

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct PhysicalCandidateRank {
    meets_speed_sla: bool,
    uses_uncompressed_weights: bool,
    kv_page_count: u32,
}

#[derive(Clone, Copy)]
struct PlacementCandidate {
    embedding_placement: EmbeddingPlacement,
    weight_compression: WeightCompression,
}

#[derive(Clone, Copy)]
struct RankedPhysicalPlan {
    rank: PhysicalCandidateRank,
    plan: StartupExecutionPlan,
}

#[derive(Clone, Copy)]
enum SlotPlanSelection {
    Infeasible,
    OutsideSlaFallback(StartupExecutionPlan),
    SlaCompliant(StartupExecutionPlan),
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
    /// Returns an SLA-compliant plan without warnings when possible, or a physically feasible
    /// outside-SLA plan with [`SlaComplianceWarning`] attached.
    ///
    /// # Errors
    ///
    /// Returns [`CapacityPlanError::ActiveSlotsExceedPhysicalCapacity`] when no lossless placement
    /// can physically fit `requested_active_slots` in device and host memory.
    pub fn plan(
        &self,
        requested_active_slots: NonZeroU32,
        hardware: &HardwareCapabilities,
    ) -> Result<StartupExecutionPlan, CapacityPlanError> {
        let fallback_plan = match self.select_for_slots(requested_active_slots, hardware) {
            SlotPlanSelection::SlaCompliant(selected) => return Ok(selected),
            SlotPlanSelection::OutsideSlaFallback(selected) => Some(selected),
            SlotPlanSelection::Infeasible => None,
        };

        let max_sla_compliant_active_slots =
            Self::max_matching_slots_below(1, requested_active_slots.get(), 0, |slots| {
                matches!(
                    self.select_for_slots(slots, hardware),
                    SlotPlanSelection::SlaCompliant(_)
                )
            });

        if let Some(selected) = fallback_plan {
            return Ok(self.attach_sla_warning(selected, max_sla_compliant_active_slots));
        }

        let max_physically_feasible_active_slots = Self::max_matching_slots_below(
            max_sla_compliant_active_slots.saturating_add(1),
            requested_active_slots.get(),
            max_sla_compliant_active_slots,
            |slots| self.has_physically_feasible_candidate(slots, hardware),
        );

        Err(CapacityPlanError::ActiveSlotsExceedPhysicalCapacity {
            served_model_id: self.profile.served_model_id,
            requested_active_slots: requested_active_slots.get(),
            max_sla_compliant_active_slots,
            max_physically_feasible_active_slots,
        })
    }

    /// Solves the optimal lossless placement for `requested_active_slots`, or picks the largest
    /// SLA-compliant active slot count when `requested_active_slots` is `None` (falling back to a
    /// 1-slot plan with [`SlaComplianceWarning`] if 1 slot fits physically outside the SLA).
    ///
    /// # Errors
    ///
    /// Returns [`CapacityPlanError::ActiveSlotsExceedPhysicalCapacity`] when no lossless placement
    /// can physically fit in device and host memory.
    pub fn plan_for_requested_or_max_active_slots(
        &self,
        requested_active_slots: Option<NonZeroU32>,
        hardware: &HardwareCapabilities,
    ) -> Result<StartupExecutionPlan, CapacityPlanError> {
        if let Some(requested) = requested_active_slots {
            return self.plan(requested, hardware);
        }
        let mut best = match self.select_for_slots(NonZeroU32::MIN, hardware) {
            SlotPlanSelection::SlaCompliant(selected) => selected,
            SlotPlanSelection::OutsideSlaFallback(selected) => {
                return Ok(self.attach_sla_warning(selected, 0));
            }
            SlotPlanSelection::Infeasible => {
                return Err(CapacityPlanError::ActiveSlotsExceedPhysicalCapacity {
                    served_model_id: self.profile.served_model_id,
                    requested_active_slots: 1,
                    max_sla_compliant_active_slots: 0,
                    max_physically_feasible_active_slots: 0,
                });
            }
        };
        for offset in 1_u32..256 {
            let nonzero = NonZeroU32::MIN.saturating_add(offset);
            if let SlotPlanSelection::SlaCompliant(selected) =
                self.select_for_slots(nonzero, hardware)
            {
                best = selected;
            } else {
                break;
            }
        }
        Ok(best)
    }

    const fn attach_sla_warning(
        &self,
        mut plan: StartupExecutionPlan,
        max_sla_compliant_active_slots: u32,
    ) -> StartupExecutionPlan {
        plan.sla_warning = Some(SlaComplianceWarning {
            served_model_id: self.profile.served_model_id,
            active_slots: plan.active_slots.get(),
            max_sla_compliant_active_slots,
            predicted_decode_millitokens_per_second_per_slot: plan
                .predicted_decode_millitokens_per_second_per_slot,
            required_decode_millitokens_per_second_per_slot: self
                .sla
                .min_decode_millitokens_per_second_per_slot,
            guaranteed_unshared_tokens_per_slot: plan.guaranteed_unshared_tokens_per_slot,
            required_guaranteed_unshared_tokens_per_slot: self
                .sla
                .min_guaranteed_unshared_tokens_per_slot,
            served_context_tokens: plan.served_context_tokens,
            required_served_context_tokens: self.sla.min_served_context_tokens,
            max_prompt_tokens: plan.max_prompt_tokens,
            required_max_prompt_tokens: self.sla.required_max_prompt_tokens,
        });
        plan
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
                hardware.device_multiprocessor_count,
                candidate,
            );

        let physically_feasible = self.is_memory_physically_feasible(&memory);
        let meets_speed_sla = predicted_decode_millitokens_per_second_per_slot
            >= min_decode_millitokens_per_second_per_slot;
        let meets_memory_sla = physically_feasible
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
                sla_warning: None,
            },
            physically_feasible,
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

    fn has_physically_feasible_candidate(
        &self,
        active_slots: NonZeroU32,
        hardware: &HardwareCapabilities,
    ) -> bool {
        Self::PLACEMENT_CANDIDATES.into_iter().any(|candidate| {
            self.evaluate_memory(active_slots, hardware, candidate)
                .is_some_and(|memory| self.is_memory_physically_feasible(&memory))
        })
    }

    const fn is_memory_physically_feasible(
        &self,
        &MemoryEvaluation {
            meets_host_memory,
            guaranteed_unshared_tokens_per_slot,
            max_prompt_tokens,
            ..
        }: &MemoryEvaluation,
    ) -> bool {
        meets_host_memory
            && guaranteed_unshared_tokens_per_slot >= self.profile.tokens_per_kv_page.get()
            && max_prompt_tokens > 0
    }

    fn max_matching_slots_below(
        lower_inclusive: u32,
        upper_exclusive: u32,
        initial_best: u32,
        predicate: impl Fn(NonZeroU32) -> bool,
    ) -> u32 {
        let mut low: u32 = lower_inclusive.max(1);
        let mut high: u32 = upper_exclusive.saturating_sub(1);
        let mut best: u32 = initial_best;
        while low <= high {
            let mid = low.saturating_add(high.saturating_sub(low) / 2);
            let slots = NonZeroU32::MIN.saturating_add(mid.saturating_sub(1));
            if predicate(slots) {
                best = mid;
                low = mid.saturating_add(1);
            } else {
                high = mid.saturating_sub(1);
            }
        }
        best
    }

    fn predict_decode_millitokens_per_second_per_slot(
        &self,
        active_slots: NonZeroU32,
        memory_bandwidth_bytes_per_second: NonZeroU64,
        device_multiprocessor_count: NonZeroU32,
        PlacementCandidate {
            embedding_placement,
            weight_compression,
        }: PlacementCandidate,
    ) -> u64 {
        let StartupExecutionProfile {
            reference_multiprocessor_count,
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
        let ref_sms = u128::from(reference_multiprocessor_count.get());
        let dev_sms = NonZeroU128::from(device_multiprocessor_count);
        let scaled_compute_nanos = u128::from(steady_state_compute_nanoseconds_per_slot_per_step)
            .saturating_mul(slots_u128)
            .saturating_mul(ref_sms)
            / dev_sms;
        let dfloat11_nanos = match weight_compression {
            WeightCompression::None => 0_u128,
            WeightCompression::Dfloat11StaticBf16 => {
                u128::from(dfloat11_decode_step_overhead_nanoseconds).saturating_mul(ref_sms)
                    / dev_sms
            }
        };
        let embed_nanos = match embedding_placement {
            EmbeddingPlacement::Device => 0_u64,
            EmbeddingPlacement::MappedPinnedHost => {
                mapped_pinned_host_embedding_step_overhead_nanoseconds
            }
        };
        let compute_nanos = u128::from(steady_state_fixed_launch_overhead_nanoseconds_per_step)
            .saturating_add(scaled_compute_nanos)
            .saturating_add(dfloat11_nanos)
            .saturating_add(u128::from(embed_nanos));
        let step_nanos = NonZeroU128::MIN
            .saturating_add(memory_nanos.saturating_add(compute_nanos).saturating_sub(1));
        u64::try_from(
            u128::from(expected_accepted_millitokens_per_step).saturating_mul(NANOS_PER_SECOND)
                / step_nanos,
        )
        .unwrap_or(u64::MAX)
    }

    fn select_for_slots(
        &self,
        active_slots: NonZeroU32,
        hardware: &HardwareCapabilities,
    ) -> SlotPlanSelection {
        let mut best_sla: Option<StartupExecutionPlan> = None;
        let mut best_physical: Option<RankedPhysicalPlan> = None;

        for candidate in Self::PLACEMENT_CANDIDATES {
            let Some(eval) = self.evaluate_candidate(active_slots, hardware, candidate) else {
                continue;
            };
            if eval.meets_speed_sla && eval.meets_memory_sla {
                if eval.plan.guaranteed_unshared_tokens_per_slot
                    >= self.sla.required_max_prompt_tokens
                    && eval.plan.served_context_tokens
                        >= self
                            .sla
                            .target_served_context_tokens
                            .min(self.profile.declared_context_tokens)
                {
                    return SlotPlanSelection::SlaCompliant(eval.plan);
                }
                let replace =
                    best_sla.is_none_or(|StartupExecutionPlan { kv_page_count, .. }| {
                        eval.plan.kv_page_count.get() > kv_page_count.get()
                    });
                if replace {
                    best_sla = Some(eval.plan);
                }
            } else if best_sla.is_none() && eval.physically_feasible {
                let rank = PhysicalCandidateRank {
                    meets_speed_sla: eval.meets_speed_sla,
                    uses_uncompressed_weights: matches!(
                        eval.plan.weight_compression,
                        WeightCompression::None
                    ),
                    kv_page_count: eval.plan.kv_page_count.get(),
                };
                if best_physical.is_none_or(
                    |RankedPhysicalPlan {
                         rank: best_rank, ..
                     }| rank > best_rank,
                ) {
                    best_physical = Some(RankedPhysicalPlan {
                        rank,
                        plan: eval.plan,
                    });
                }
            }
        }

        best_sla.map_or_else(
            || {
                best_physical.map_or(
                    SlotPlanSelection::Infeasible,
                    |RankedPhysicalPlan { plan, .. }| SlotPlanSelection::OutsideSlaFallback(plan),
                )
            },
            SlotPlanSelection::SlaCompliant,
        )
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
            reference_multiprocessor_count: NonZeroU32::MIN.saturating_add(169),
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
        assert!(plan_16.sla_warning.is_none());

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
        assert!(plan_32.sla_warning.is_none());

        let plan_auto = planner
            .plan_for_requested_or_max_active_slots(None, &hw)
            .unwrap();
        assert!(plan_auto.active_slots.get() >= 32);
        assert!(plan_auto.predicted_decode_millitokens_per_second_per_slot >= 100_000);
        assert!(plan_auto.sla_warning.is_none());
    }

    #[test]
    fn warns_for_physically_feasible_outside_sla_plans() {
        let hw = rtx_5090_hardware();
        let planner = StartupExecutionPlanner::new(
            qwen4_rtx5090_profile(),
            ServingSlaContract::qwen4_interactive(),
        );

        let plan_64 = planner
            .plan(NonZeroU32::MIN.saturating_add(63), &hw)
            .unwrap();
        assert_eq!(
            plan_64.embedding_placement,
            EmbeddingPlacement::MappedPinnedHost
        );
        assert_eq!(plan_64.weight_compression, WeightCompression::None);
        let warning_64 = plan_64.sla_warning.unwrap();
        assert_eq!(warning_64.active_slots, 64);
        assert!((32..64).contains(&warning_64.max_sla_compliant_active_slots));
        assert!(
            warning_64.predicted_decode_millitokens_per_second_per_slot
                < warning_64.required_decode_millitokens_per_second_per_slot
        );

        let tight_vram_hw = HardwareCapabilities {
            device_memory_budget_bytes: 27_000_000_000,
            ..hw
        };
        let plan_32_tight = planner
            .plan(NonZeroU32::MIN.saturating_add(31), &tight_vram_hw)
            .unwrap();
        let warning_tight = plan_32_tight.sla_warning.unwrap();
        assert_eq!(warning_tight.active_slots, 32);
        assert!(warning_tight.max_sla_compliant_active_slots < 32);

        let slow_bandwidth_hw = HardwareCapabilities {
            device_memory_bandwidth_bytes_per_second: NonZeroU64::MIN
                .saturating_add(400_000_000_000),
            ..hw
        };
        let auto_outside_sla = planner
            .plan_for_requested_or_max_active_slots(None, &slow_bandwidth_hw)
            .unwrap();
        assert_eq!(auto_outside_sla.active_slots, NonZeroU32::MIN);
        assert_eq!(
            auto_outside_sla
                .sla_warning
                .unwrap()
                .max_sla_compliant_active_slots,
            0
        );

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
        assert!(plan_32_smaller.sla_warning.is_none());
    }

    #[test]
    fn rejects_physically_impossible_active_slots() {
        let hw = rtx_5090_hardware();
        let planner = StartupExecutionPlanner::new(
            qwen4_rtx5090_profile(),
            ServingSlaContract::qwen4_interactive(),
        );

        let impossible_slots_err = planner.plan(NonZeroU32::MIN.saturating_add(199), &hw);
        assert!(matches!(
            impossible_slots_err,
            Err(CapacityPlanError::ActiveSlotsExceedPhysicalCapacity {
                requested_active_slots: 200,
                max_sla_compliant_active_slots,
                max_physically_feasible_active_slots,
                ..
            }) if (32..200).contains(&max_sla_compliant_active_slots)
                && (64..200).contains(&max_physically_feasible_active_slots)
        ));

        let tiny_vram_hw = HardwareCapabilities {
            device_memory_budget_bytes: 1_000_000_000,
            ..hw
        };
        assert!(matches!(
            planner.plan_for_requested_or_max_active_slots(None, &tiny_vram_hw),
            Err(CapacityPlanError::ActiveSlotsExceedPhysicalCapacity {
                max_sla_compliant_active_slots: 0,
                max_physically_feasible_active_slots: 0,
                ..
            })
        ));

        let barely_vram_hw = HardwareCapabilities {
            device_memory_budget_bytes: 22_700_000_000,
            ..hw
        };
        assert!(matches!(
            planner.plan(NonZeroU32::MIN, &barely_vram_hw),
            Err(CapacityPlanError::ActiveSlotsExceedPhysicalCapacity {
                max_sla_compliant_active_slots: 0,
                max_physically_feasible_active_slots: 0,
                ..
            })
        ));

        let single_kv_page_hw = HardwareCapabilities {
            device_memory_budget_bytes: 22_716_500_000,
            ..hw
        };
        assert!(matches!(
            planner.plan(NonZeroU32::MIN, &single_kv_page_hw),
            Err(CapacityPlanError::ActiveSlotsExceedPhysicalCapacity {
                max_sla_compliant_active_slots: 0,
                max_physically_feasible_active_slots: 0,
                ..
            })
        ));

        let tight_host_hw = HardwareCapabilities {
            host_available_memory_bytes: 1_000_000_000,
            ..hw
        };
        assert!(matches!(
            planner.plan(NonZeroU32::MIN.saturating_add(31), &tight_host_hw),
            Err(CapacityPlanError::ActiveSlotsExceedPhysicalCapacity { .. })
        ));
    }

    #[test]
    fn scales_compute_and_dfloat11_latency_with_multiprocessor_count() {
        let base_hw = rtx_5090_hardware();
        let planner = StartupExecutionPlanner::new(
            qwen4_rtx5090_profile(),
            ServingSlaContract::qwen4_interactive(),
        );
        let fewer_sm_hw = HardwareCapabilities {
            device_multiprocessor_count: NonZeroU32::MIN.saturating_add(109),
            ..base_hw
        };
        let more_sm_hw = HardwareCapabilities {
            device_multiprocessor_count: NonZeroU32::MIN.saturating_add(187),
            ..base_hw
        };
        let slots_32 = NonZeroU32::MIN.saturating_add(31);
        let plan_fewer = planner.plan(slots_32, &fewer_sm_hw).unwrap();
        let plan_base = planner.plan(slots_32, &base_hw).unwrap();
        let plan_more = planner.plan(slots_32, &more_sm_hw).unwrap();

        assert!(
            plan_fewer.predicted_decode_millitokens_per_second_per_slot
                < plan_base.predicted_decode_millitokens_per_second_per_slot
        );
        assert!(
            plan_base.predicted_decode_millitokens_per_second_per_slot
                < plan_more.predicted_decode_millitokens_per_second_per_slot
        );
    }
}
