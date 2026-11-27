use mist_cuda_kernels::cuda_kernel::CudaKernel;

fn main() {
    print!("{}", CudaKernel::clang_compilation_database());
}
