use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::delta_rule_input_launches::DeltaRuleInputLaunches;
use crate::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_launch::KernelLaunch;
use crate::kernel_launch_list::KernelLaunchList;
use crate::kernel_launch_list_entry::KernelLaunchListEntry;
use crate::shaped_kernel_launch::ShapedKernelLaunch;

#[derive(Clone, Debug)]
pub struct KernelLaunchListBuilder<TCountExpression: CountExpression> {
    step_capacity: TCountExpression::Counts,
    launches: Vec<KernelLaunchListEntry<TCountExpression>>,
}

impl<TCountExpression: CountExpression> KernelLaunchListBuilder<TCountExpression> {
    #[must_use]
    pub const fn new(step_capacity: TCountExpression::Counts) -> Self {
        Self {
            step_capacity,
            launches: Vec::new(),
        }
    }

    #[must_use]
    pub fn finish(self) -> KernelLaunchList<TCountExpression> {
        let Self {
            step_capacity,
            launches,
        } = self;

        KernelLaunchList {
            step_capacity,
            launches,
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a launch whose arguments are invalid at the step capacity, which every round the list launches must fit.
    pub fn push(&mut self, launch: KernelLaunch<TCountExpression>) -> Result<(), CudaKernelsError> {
        Self::validated_shape(&launch.resolve(self.step_capacity)).map(|fixed_shape| {
            self.launches.push(KernelLaunchListEntry::Shaped(Box::new(
                ShapedKernelLaunch {
                    launch,
                    fixed_shape,
                },
            )));
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of the convolution and gate derivation, the chunk coefficients or their launch for one new token per sequence, whichever is invalid at the step capacity.
    pub fn push_delta_rule_input_launches(
        &mut self,
        arguments: DeriveDeltaRuleInputs<TCountExpression>,
    ) -> Result<(), CudaKernelsError> {
        let at_capacity = arguments.resolve(self.step_capacity);
        let convolution_and_token_gates_shape =
            at_capacity.convolution_and_token_gates.fixed_launch_shape();
        let head_normalization_and_chunk_coefficients_shape = at_capacity
            .head_normalization_and_chunk_coefficients
            .fixed_launch_shape();
        let one_new_token_per_sequence_launch_shape = at_capacity.fixed_launch_shape();

        at_capacity
            .convolution_and_token_gates
            .validate(convolution_and_token_gates_shape)
            .and_then(|()| {
                at_capacity
                    .head_normalization_and_chunk_coefficients
                    .validate()
            })
            .and_then(|()| at_capacity.validate(one_new_token_per_sequence_launch_shape))
            .map(|()| {
                self.launches
                    .push(KernelLaunchListEntry::DeltaNetInputs(Box::new(
                        DeltaRuleInputLaunches {
                            arguments,
                            convolution_and_token_gates_shape,
                            head_normalization_and_chunk_coefficients_shape,
                            one_new_token_per_sequence_launch_shape,
                        },
                    )));
            })
    }

    fn validated_shape(launch: &KernelLaunch) -> Result<FixedLaunchShape, CudaKernelsError> {
        let fixed_shape = launch.fixed_launch_shape();

        launch.validate(fixed_shape).map(|()| fixed_shape)
    }
}
