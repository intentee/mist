use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_routed_experts_kernels::expert_tiles::ExpertTiles;

use crate::add_gated_shared_expert::AddGatedSharedExpert;
use crate::bf16_expert_linear_gathering_rows::Bf16ExpertLinearGatheringRows;
use crate::bf16_expert_linear_grouped_rows::Bf16ExpertLinearGroupedRows;
use crate::qwen4_moe_kernel::Qwen4MoeKernel;
use crate::qwen4_moe_kernels_error::Qwen4MoeKernelsError;
use crate::qwen4_moe_launch::Qwen4MoeLaunch;
use crate::route_tokens_with_shared_gate::RouteTokensWithSharedGate;

/// Loaded Qwen4 mixture-of-experts CUDA kernel family.
#[derive(Debug)]
pub struct Qwen4MoeKernels {
    kernels: LoadedCudaKernelFamily<Qwen4MoeKernel>,
}

impl Qwen4MoeKernels {
    /// Loads all Qwen4 mixture-of-experts kernels into `device`'s primary context.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4MoeKernelsError::KernelsNotLoaded`] if any module fails to load.
    pub fn load(device: &CudaDevice) -> Result<Self, Qwen4MoeKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(Qwen4MoeKernelsError::KernelsNotLoaded)
    }

    /// Validates and enqueues one Qwen4 mixture-of-experts kernel on `stream`.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4MoeKernelsError`] on validation failure or driver launch error.
    pub fn launch_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        launch: &Qwen4MoeLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4MoeKernelsError> {
        launch.validate()?;
        let planned = launch.planned_launch();
        match *launch {
            Qwen4MoeLaunch::AddGatedSharedExpert(args) => {
                self.launch_add_gated(device, stream, args, planned, dependent_launch)
            }
            Qwen4MoeLaunch::Bf16ExpertLinearGatheringRows(args) => {
                self.launch_bf16_gathering(device, stream, args, planned, dependent_launch)
            }
            Qwen4MoeLaunch::Bf16ExpertLinearGroupedRows(args) => {
                self.launch_bf16_grouped(device, stream, args, planned, dependent_launch)
            }
            Qwen4MoeLaunch::RouteTokensWithSharedGate(args) => {
                self.launch_route_tokens(device, stream, args, planned, dependent_launch)
            }
        }
    }

    /// Unloads all loaded Qwen4 mixture-of-experts kernel modules.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4MoeKernelsError::KernelsNotUnloaded`] if any module fails to unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), Qwen4MoeKernelsError> {
        self.kernels
            .unload(device)
            .map_err(Qwen4MoeKernelsError::KernelsNotUnloaded)
    }

    fn launch_add_gated(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        AddGatedSharedExpert {
            routed_output,
            shared_output,
            shared_expert_gate_scales,
            hidden_size,
            token_count,
            combined_output,
        }: AddGatedSharedExpert,
        planned: PlannedKernelLaunch<Qwen4MoeKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4MoeKernelsError> {
        let mut routed_ptr = routed_output.device_pointer;
        let mut shared_ptr = shared_output.device_pointer;
        let mut gate_ptr = shared_expert_gate_scales.device_pointer;
        let mut hidden_arg = hidden_size.get();
        let mut tokens_arg = token_count.get();
        let mut out_ptr = combined_output.device_pointer;
        let mut dep_arg = dependent_launch.kernel_parameter();

        self.kernels
            .launch_on_stream(
                device,
                stream,
                planned,
                &mut [
                    (&raw mut routed_ptr).cast(),
                    (&raw mut shared_ptr).cast(),
                    (&raw mut gate_ptr).cast(),
                    (&raw mut hidden_arg).cast(),
                    (&raw mut tokens_arg).cast(),
                    (&raw mut out_ptr).cast(),
                    (&raw mut dep_arg).cast(),
                ],
            )
            .map_err(Qwen4MoeKernelsError::KernelNotRun)
    }

    fn launch_bf16_gathering(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        Bf16ExpertLinearGatheringRows {
            token_input_rows,
            grouped_row_token_indices,
            expert_weights,
            expert_tiles:
                ExpertTiles {
                    experts,
                    first_rows,
                    row_counts,
                    count,
                },
            input_column_count,
            output_column_count,
            output_rows,
            ..
        }: Bf16ExpertLinearGatheringRows,
        planned: PlannedKernelLaunch<Qwen4MoeKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4MoeKernelsError> {
        let mut input_ptr = token_input_rows.device_pointer;
        let mut token_idx_ptr = grouped_row_token_indices.device_pointer;
        let mut weight_ptr = expert_weights.device_pointer;
        let mut tile_exp_ptr = experts.device_pointer;
        let mut tile_first_ptr = first_rows.device_pointer;
        let mut tile_rows_ptr = row_counts.device_pointer;
        let mut tile_cnt_ptr = count.device_pointer;
        let mut in_col_arg = input_column_count.get();
        let mut out_col_arg = output_column_count.get();
        let mut out_ptr = output_rows.device_pointer;
        let mut dep_arg = dependent_launch.kernel_parameter();

        self.kernels
            .launch_on_stream(
                device,
                stream,
                planned,
                &mut [
                    (&raw mut input_ptr).cast(),
                    (&raw mut token_idx_ptr).cast(),
                    (&raw mut weight_ptr).cast(),
                    (&raw mut tile_exp_ptr).cast(),
                    (&raw mut tile_first_ptr).cast(),
                    (&raw mut tile_rows_ptr).cast(),
                    (&raw mut tile_cnt_ptr).cast(),
                    (&raw mut in_col_arg).cast(),
                    (&raw mut out_col_arg).cast(),
                    (&raw mut out_ptr).cast(),
                    (&raw mut dep_arg).cast(),
                ],
            )
            .map_err(Qwen4MoeKernelsError::KernelNotRun)
    }

    fn launch_bf16_grouped(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        Bf16ExpertLinearGroupedRows {
            grouped_input_rows,
            expert_weights,
            expert_tiles:
                ExpertTiles {
                    experts,
                    first_rows,
                    row_counts,
                    count,
                },
            input_column_count,
            output_column_count,
            output_rows,
            ..
        }: Bf16ExpertLinearGroupedRows,
        planned: PlannedKernelLaunch<Qwen4MoeKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4MoeKernelsError> {
        let mut input_ptr = grouped_input_rows.device_pointer;
        let mut weight_ptr = expert_weights.device_pointer;
        let mut tile_exp_ptr = experts.device_pointer;
        let mut tile_first_ptr = first_rows.device_pointer;
        let mut tile_rows_ptr = row_counts.device_pointer;
        let mut tile_cnt_ptr = count.device_pointer;
        let mut in_col_arg = input_column_count.get();
        let mut out_col_arg = output_column_count.get();
        let mut out_ptr = output_rows.device_pointer;
        let mut dep_arg = dependent_launch.kernel_parameter();

        self.kernels
            .launch_on_stream(
                device,
                stream,
                planned,
                &mut [
                    (&raw mut input_ptr).cast(),
                    (&raw mut weight_ptr).cast(),
                    (&raw mut tile_exp_ptr).cast(),
                    (&raw mut tile_first_ptr).cast(),
                    (&raw mut tile_rows_ptr).cast(),
                    (&raw mut tile_cnt_ptr).cast(),
                    (&raw mut in_col_arg).cast(),
                    (&raw mut out_col_arg).cast(),
                    (&raw mut out_ptr).cast(),
                    (&raw mut dep_arg).cast(),
                ],
            )
            .map_err(Qwen4MoeKernelsError::KernelNotRun)
    }

    fn launch_route_tokens(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        RouteTokensWithSharedGate {
            router_logits,
            token_input_rows,
            shared_expert_gate_weight,
            hidden_size,
            expert_count,
            experts_per_token,
            token_count,
            token_experts,
            token_expert_routing_weights,
            shared_expert_gate_scales,
        }: RouteTokensWithSharedGate,
        planned: PlannedKernelLaunch<Qwen4MoeKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), Qwen4MoeKernelsError> {
        let mut logits_ptr = router_logits.device_pointer;
        let mut input_ptr = token_input_rows.device_pointer;
        let mut shared_weight_ptr = shared_expert_gate_weight.device_pointer;
        let mut hidden_arg = hidden_size.get();
        let mut experts_arg = expert_count.get();
        let mut topk_arg = experts_per_token.get();
        let mut tokens_arg = token_count.get();
        let mut token_exp_ptr = token_experts.device_pointer;
        let mut weights_ptr = token_expert_routing_weights.device_pointer;
        let mut shared_w_ptr = shared_expert_gate_scales.device_pointer;
        let mut dep_arg = dependent_launch.kernel_parameter();

        self.kernels
            .launch_on_stream(
                device,
                stream,
                planned,
                &mut [
                    (&raw mut logits_ptr).cast(),
                    (&raw mut input_ptr).cast(),
                    (&raw mut shared_weight_ptr).cast(),
                    (&raw mut hidden_arg).cast(),
                    (&raw mut experts_arg).cast(),
                    (&raw mut topk_arg).cast(),
                    (&raw mut tokens_arg).cast(),
                    (&raw mut token_exp_ptr).cast(),
                    (&raw mut weights_ptr).cast(),
                    (&raw mut shared_w_ptr).cast(),
                    (&raw mut dep_arg).cast(),
                ],
            )
            .map_err(Qwen4MoeKernelsError::KernelNotRun)
    }
}
