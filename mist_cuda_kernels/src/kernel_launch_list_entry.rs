use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_batch_dimension_expressions::dependent_launch::DependentLaunch;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernel::EmbeddingLookupKernel;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_launch::EmbeddingLookupLaunch;

use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::round_planned_launches::RoundPlannedLaunches;
use crate::unsplit_kernel_launch_list_entry::UnsplitKernelLaunchListEntry;

#[derive(Clone, Debug)]
pub enum KernelLaunchListEntry<TCountExpression: CountExpression> {
    EmbeddingLookup {
        launch: Box<EmbeddingLookupLaunch<TCountExpression>>,
        geometry_index: usize,
    },
    Unsplit(UnsplitKernelLaunchListEntry<TCountExpression>),
}

impl<TCountExpression: CountExpression> KernelLaunchListEntry<TCountExpression> {
    pub fn enqueue(
        &self,
        kernels: &CudaKernels,
        round_counts: &TCountExpression::RoundCounts,
        round_planned_launches: &RoundPlannedLaunches,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        match self {
            Self::EmbeddingLookup {
                launch,
                geometry_index,
            } => Self::enqueue_embedding_lookup(
                kernels,
                &launch.resolve(round_counts),
                &round_planned_launches.embedding_lookups,
                *geometry_index,
            ),
            Self::Unsplit(entry) => entry.enqueue(
                kernels,
                round_counts,
                round_planned_launches,
                dependent_launch,
            ),
        }
    }

    fn enqueue_embedding_lookup(
        kernels: &CudaKernels,
        launch: &EmbeddingLookupLaunch,
        embedding_lookups: &[PlannedKernelLaunch<EmbeddingLookupKernel>],
        geometry_index: usize,
    ) -> Result<(), CudaKernelsError> {
        embedding_lookups
            .get(geometry_index)
            .copied()
            .ok_or(
                CudaKernelsError::EmbeddingLookupGeometryNotInRoundPlannedLaunches {
                    geometry_index,
                },
            )
            .and_then(|planned| {
                kernels
                    .embedding_lookup()
                    .launch(kernels.device(), launch, planned)
                    .map_err(CudaKernelsError::EmbeddingLookupKernelNotLaunched)
            })
    }
}
