use std::num::NonZeroU32;

use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_dense_projection_kernels::projection_output_segment::ProjectionOutputSegment;
use mist_cuda_dense_projection_kernels::projection_output_segments::ProjectionOutputSegments;
use mist_cuda_dense_projection_kernels::router_and_split_output_linear_rows::RouterAndSplitOutputLinearRows;
use mist_cuda_dense_projection_kernels::split_output_linear_rows::SplitOutputLinearRows;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::bf16_rounding::Bf16Rounding;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;

fn run_router_and_split_case(
    kernels: &KernelFamilies,
    rows: NonZeroU32,
    input_cols: NonZeroU32,
    router_cols: NonZeroU32,
    shared_inter: NonZeroU32,
) -> Result<RouterAndSplitComparison, KernelFamiliesTestsError> {
    let device = kernels.device();
    let mem = KernelCaseDeviceMemory { device };
    let input_bytes = Bf16Rounding::deterministic_bytes(
        (rows.get().saturating_mul(input_cols.get())) as usize,
        0x701_u64.saturating_add(u64::from(rows.get())),
    );
    let router_weight_bytes = Bf16Rounding::deterministic_bytes(
        (router_cols.get().saturating_mul(input_cols.get())) as usize,
        0x702,
    );
    let shared_weight_bytes = Bf16Rounding::deterministic_bytes(
        (shared_inter
            .get()
            .saturating_mul(2)
            .saturating_mul(input_cols.get())) as usize,
        0x703,
    );
    let combined_weight_bytes = [
        router_weight_bytes.as_slice(),
        shared_weight_bytes.as_slice(),
    ]
    .concat();

    let router_out_bytes =
        (rows.get().saturating_mul(router_cols.get()) as usize).saturating_mul(size_of::<f32>());
    let shared_seg_bytes =
        (rows.get().saturating_mul(shared_inter.get()) as usize).saturating_mul(size_of::<u16>());

    let d_input = mem.uploaded(&input_bytes)?;
    let d_combined_weight = mem.uploaded(&combined_weight_bytes)?;
    let d_router_weight = mem.uploaded(&router_weight_bytes)?;
    let d_shared_weight = mem.uploaded(&shared_weight_bytes)?;
    let d_fused_router = mem.allocated(router_out_bytes)?;
    let d_fused_gate = mem.allocated(shared_seg_bytes)?;
    let d_fused_up = mem.allocated(shared_seg_bytes)?;
    let d_ref_router = mem.allocated(router_out_bytes)?;
    let d_ref_gate = mem.allocated(shared_seg_bytes)?;
    let d_ref_up = mem.allocated(shared_seg_bytes)?;

    let seg = |output_rows| ProjectionOutputSegment {
        output_column_count: shared_inter,
        output_rows,
    };

    kernels
        .dense_projection()
        .router_and_split_output_linear_rows(
            device,
            RouterAndSplitOutputLinearRows {
                input_rows: d_input.region,
                weight: d_combined_weight.region,
                row_count: rows,
                input_column_count: input_cols,
                router_column_count: router_cols,
                router_logits: d_fused_router.region,
                output_segments: ProjectionOutputSegments::Two([
                    seg(d_fused_gate.region),
                    seg(d_fused_up.region),
                ]),
            },
        )
        .and_then(|()| {
            kernels.dense_projection().router_logit_rows(
                device,
                LinearRows {
                    input_rows: d_input.region,
                    weight: d_router_weight.region,
                    row_count: rows,
                    input_column_count: input_cols,
                    output_column_count: router_cols,
                    output_rows: d_ref_router.region,
                },
            )
        })
        .and_then(|()| {
            kernels.dense_projection().split_output_linear_rows(
                device,
                SplitOutputLinearRows {
                    input_rows: d_input.region,
                    weight: d_shared_weight.region,
                    row_count: rows,
                    input_column_count: input_cols,
                    output_segments: ProjectionOutputSegments::Two([
                        seg(d_ref_gate.region),
                        seg(d_ref_up.region),
                    ]),
                },
            )
        })
        .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)?;

    Ok(RouterAndSplitComparison {
        fused: RouterAndSplitOutputs {
            router: mem.downloaded_bytes(&d_fused_router)?,
            gate: mem.downloaded_bytes(&d_fused_gate)?,
            up: mem.downloaded_bytes(&d_fused_up)?,
        },
        separate: RouterAndSplitOutputs {
            router: mem.downloaded_bytes(&d_ref_router)?,
            gate: mem.downloaded_bytes(&d_ref_gate)?,
            up: mem.downloaded_bytes(&d_ref_up)?,
        },
    })
}

#[derive(Debug, Eq, PartialEq)]
struct RouterAndSplitOutputs {
    router: Vec<u8>,
    gate: Vec<u8>,
    up: Vec<u8>,
}

struct RouterAndSplitComparison {
    fused: RouterAndSplitOutputs,
    separate: RouterAndSplitOutputs,
}

#[test]
fn router_and_split_output_linear_rows_equal_separate_router_and_split_launches() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let input_cols = NonZeroU32::new(256).unwrap();
    let shared_inter = NonZeroU32::new(96).unwrap();

    for (row_count, router_cols) in [(5_u32, 64_u32), (13, 20), (35, 64)] {
        let RouterAndSplitComparison { fused, separate } = run_router_and_split_case(
            &kernels,
            NonZeroU32::new(row_count).unwrap(),
            input_cols,
            NonZeroU32::new(router_cols).unwrap(),
            shared_inter,
        )
        .unwrap();
        assert_eq!(fused, separate);
    }
}
