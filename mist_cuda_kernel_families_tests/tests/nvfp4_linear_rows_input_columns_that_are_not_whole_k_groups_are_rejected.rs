use std::num::NonZeroU32;

use mist_cuda_dense_projection_kernels::dense_projection_kernel::DenseProjectionKernel;
use mist_cuda_dense_projection_kernels::dense_projection_kernels_error::DenseProjectionKernelsError;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;
use mist_cuda_kernel_families_tests::nvfp4_linear_rows_case::Nvfp4LinearRowsCase;
use mist_cuda_projection_tile_shapes::projection_tile_shapes_error::ProjectionTileShapesError;

#[test]
fn nvfp4_linear_rows_input_columns_that_are_not_whole_k_groups_are_rejected() {
    let case = Nvfp4LinearRowsCase::seeded(
        NonZeroU32::MIN,
        NonZeroU32::new(96).unwrap(),
        NonZeroU32::new(4).unwrap(),
    )
    .unwrap();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();

    assert!(matches!(
        case.kernel_output_bytes(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels
        ),
        Err(KernelFamiliesTestsError::DenseProjectionKernelNotRun(
            DenseProjectionKernelsError::LaunchOutsideTileShapes(
                ProjectionTileShapesError::Nvfp4MmaInputColumnsNotWholeKGroups {
                    kernel: DenseProjectionKernel::Nvfp4LinearMmaShortTiles,
                    input_column_count: 96,
                    k_group_input_columns: 64,
                }
            )
        ))
    ));
}
