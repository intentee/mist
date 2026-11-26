use std::num::NonZeroU64;

use serde::Serialize;

use mist_backend::backend_profile::BackendProfile;
use mist_device_profile::device_profile::DeviceProfile;
use mist_model_memory_footprint::model_memory_footprint::ModelMemoryFootprint;
use mist_model_variant::model_variant::ModelVariant;

use crate::capacity_plan_error::CapacityPlanError;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct CapacityPlan {
    pub bytes_per_kv_page: u64,
    pub kv_page_count: u64,
    pub state_slot_count: u64,
    pub max_kv_pages_per_sequence: u64,
    pub kv_pages_per_state_snapshot: u64,
}

impl CapacityPlan {
    /// # Errors
    ///
    /// Returns the [`CapacityPlanError`] that names the first reservation the device budget cannot hold.
    pub fn new(
        variant: &dyn ModelVariant,
        device: &dyn DeviceProfile,
        backend_profile: &BackendProfile,
    ) -> Result<Self, CapacityPlanError> {
        ModelMemoryFootprint::new(variant.architecture(), backend_profile.tokens_per_kv_page)
            .map_err(CapacityPlanError::ModelMemoryFootprint)
            .and_then(|footprint| {
                Self::fit_into_device_budget(variant, device, backend_profile, footprint)
            })
    }

    /// # Errors
    ///
    /// Returns the [`CapacityPlanError`] that names the first reservation the device budget cannot hold once the backend's state slots are cut to those that leave room for one full-context sequence.
    pub fn with_most_state_slots(
        variant: &dyn ModelVariant,
        device: &dyn DeviceProfile,
        backend_profile: &BackendProfile,
    ) -> Result<Self, CapacityPlanError> {
        ModelMemoryFootprint::new(variant.architecture(), backend_profile.tokens_per_kv_page)
            .map_err(CapacityPlanError::ModelMemoryFootprint)
            .and_then(|footprint| {
                let fitting_state_slot_count =
                    Self::checked_spare_bytes_beside_full_context_sequence(
                        variant,
                        device,
                        backend_profile,
                        &footprint,
                    )
                    .map_or(0, |spare_bytes| {
                        spare_bytes
                            .checked_div(footprint.bytes_per_state_slot)
                            .map_or(backend_profile.state_slot_count, |fitting| {
                                fitting.min(backend_profile.state_slot_count)
                            })
                    });

                Self::fit_into_device_budget(
                    variant,
                    device,
                    &BackendProfile {
                        state_slot_count: fitting_state_slot_count,
                        ..*backend_profile
                    },
                    footprint,
                )
            })
            .and_then(|plan| {
                let served_model_id = variant.served_model_id();

                (plan.state_slot_count > 0).then_some(plan).ok_or(
                    CapacityPlanError::NoStateSlotBesideFullContextSequence { served_model_id },
                )
            })
    }

    fn fit_into_device_budget(
        variant: &dyn ModelVariant,
        device: &dyn DeviceProfile,
        &BackendProfile {
            tokens_per_kv_page,
            workspace_bytes,
            graph_pool_bytes,
            state_slot_count,
            ..
        }: &BackendProfile,
        ModelMemoryFootprint {
            weight_bytes,
            bytes_per_kv_page,
            bytes_per_state_slot,
        }: ModelMemoryFootprint,
    ) -> Result<Self, CapacityPlanError> {
        let served_model_id = variant.served_model_id();
        let memory_budget_bytes = device.memory_budget_bytes();
        let remaining_bytes = weight_bytes
            .checked_add(workspace_bytes)
            .and_then(|fixed_bytes| fixed_bytes.checked_add(graph_pool_bytes))
            .and_then(|fixed_bytes| memory_budget_bytes.checked_sub(fixed_bytes))
            .ok_or(CapacityPlanError::FixedCostsExceedBudget {
                served_model_id,
                memory_budget_bytes,
                weight_bytes,
                workspace_bytes,
                graph_pool_bytes,
            })?;
        let kv_page_pool_bytes = state_slot_count
            .checked_mul(bytes_per_state_slot)
            .and_then(|state_slot_pool_bytes| remaining_bytes.checked_sub(state_slot_pool_bytes))
            .ok_or(CapacityPlanError::StateSlotsExceedRemainingBudget {
                served_model_id,
                state_slot_count,
                bytes_per_state_slot,
                remaining_bytes,
            })?;
        let kv_page_count = kv_page_pool_bytes / bytes_per_kv_page;
        let max_kv_pages_per_sequence = variant
            .max_context_tokens()
            .div_ceil(tokens_per_kv_page.get());

        if kv_page_count < max_kv_pages_per_sequence {
            return Err(CapacityPlanError::MaxContextSequenceDoesNotFit {
                served_model_id,
                kv_page_count,
                max_kv_pages_per_sequence,
            });
        }

        Ok(Self {
            bytes_per_kv_page: bytes_per_kv_page.get(),
            kv_page_count,
            state_slot_count,
            max_kv_pages_per_sequence,
            kv_pages_per_state_snapshot: bytes_per_state_slot.div_ceil(bytes_per_kv_page.get()),
        })
    }

    #[must_use]
    pub const fn state_snapshot_interval_in_kv_pages(&self) -> NonZeroU64 {
        NonZeroU64::MIN.saturating_add(self.kv_pages_per_state_snapshot.saturating_sub(1))
    }

    fn checked_spare_bytes_beside_full_context_sequence(
        variant: &dyn ModelVariant,
        device: &dyn DeviceProfile,
        &BackendProfile {
            tokens_per_kv_page,
            workspace_bytes,
            graph_pool_bytes,
            ..
        }: &BackendProfile,
        &ModelMemoryFootprint {
            weight_bytes,
            bytes_per_kv_page,
            ..
        }: &ModelMemoryFootprint,
    ) -> Option<u64> {
        variant
            .max_context_tokens()
            .div_ceil(tokens_per_kv_page.get())
            .checked_mul(bytes_per_kv_page.get())
            .and_then(|full_context_sequence_bytes| {
                weight_bytes
                    .checked_add(workspace_bytes)
                    .and_then(|fixed_bytes| fixed_bytes.checked_add(graph_pool_bytes))
                    .and_then(|fixed_bytes| fixed_bytes.checked_add(full_context_sequence_bytes))
            })
            .and_then(|reserved_bytes| device.memory_budget_bytes().checked_sub(reserved_bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::CapacityPlan;

    #[test]
    fn state_snapshots_fall_on_every_kv_page_without_recurrent_state() {
        assert_eq!(
            CapacityPlan {
                bytes_per_kv_page: 1,
                kv_page_count: 1,
                state_slot_count: 1,
                max_kv_pages_per_sequence: 1,
                kv_pages_per_state_snapshot: 0,
            }
            .state_snapshot_interval_in_kv_pages()
            .get(),
            1
        );
    }
}
