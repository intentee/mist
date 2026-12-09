use std::path::Path;

use serde_json::Value;

use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_dense_projection_kernels::constants::DENSE_PROJECTION_KERNEL_CLANG_COMPILATION_DATABASE;
use mist_cuda_dense_projection_kernels::dense_projection_kernel::DenseProjectionKernel;

#[test]
fn kernel_compilation_database_lists_every_kernel_source_once() {
    let mut compiled_sources: Vec<String> =
        serde_json::from_str::<Vec<Value>>(DENSE_PROJECTION_KERNEL_CLANG_COMPILATION_DATABASE)
            .unwrap()
            .iter()
            .map(|command| {
                Path::new(command.get("file").unwrap().as_str().unwrap())
                    .file_name()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_owned()
            })
            .collect();
    let mut kernel_sources: Vec<String> = DenseProjectionKernel::all()
        .iter()
        .map(|kernel| format!("{}.cu", kernel.image().function_name.to_str().unwrap()))
        .collect();

    compiled_sources.sort();
    kernel_sources.sort();

    assert_eq!(compiled_sources, kernel_sources);
}
