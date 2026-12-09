CARGO_HOME ?= $(HOME)/.cargo
HEISENBERG ?= heisenberg
RUST_SYSROOT := $(shell rustc --print sysroot)
HEISENBERG_WORKSPACE_ARGUMENTS := --cargo-home "$(CARGO_HOME)" --sysroot "$(RUST_SYSROOT)" --workspace "$(CURDIR)"

.DELETE_ON_ERROR:

target/cuda_lint/compile_commands.json: $(wildcard mist_cuda_kernels/kernels/*) $(wildcard mist_cuda_kernels/build/*.rs) $(wildcard mist_cuda_gptq_kernels/kernels/*) $(wildcard mist_cuda_gptq_kernels/build/*.rs) $(wildcard mist_cuda_cubin_kernel_launcher_tests/kernels/*) $(wildcard mist_cuda_cubin_kernel_launcher_tests/build/*.rs) $(wildcard mist_cuda_build/src/*.rs) $(wildcard mist_cuda_build/headers/*) mist_cuda_compilation_database_printer/src/main.rs
	mkdir -p target/cuda_lint
	cargo run --quiet --package mist_cuda_compilation_database_printer --bin mist_cuda_compilation_database_printer --features cuda > $@

.PHONY: clippy
clippy:
	cargo clippy --workspace --all-targets -- --deny warnings

.PHONY: clippy.cuda
clippy.cuda:
	cargo clippy --workspace --all-targets --features cuda -- --deny warnings

target/fetched/Cargo.lock: Cargo.lock
	cargo fetch
	mkdir -p target/fetched
	cp Cargo.lock $@

.PHONY: fetch
fetch: target/fetched/Cargo.lock

.PHONY: fmt
fmt:
	cargo fmt --all

.PHONY: fmt.check
fmt.check:
	cargo fmt --all --check

.PHONY: heisenberg.check
heisenberg.check: target/fetched/Cargo.lock
	$(HEISENBERG) check --configuration default --configuration cuda $(HEISENBERG_WORKSPACE_ARGUMENTS)

.PHONY: lint.cuda
lint.cuda: target/cuda_lint/compile_commands.json
	clang-tidy -p target/cuda_lint --extra-arg=--cuda-path=$(CUDA_PATH) $(wildcard mist_cuda_kernels/kernels/*.cu) $(wildcard mist_cuda_gptq_kernels/kernels/*.cu) $(wildcard mist_cuda_cubin_kernel_launcher_tests/kernels/*.cu)

.PHONY: test
test: target/fetched/Cargo.lock
	$(HEISENBERG) test --configuration default $(HEISENBERG_WORKSPACE_ARGUMENTS)

.PHONY: test.cuda
test.cuda: target/fetched/Cargo.lock
	$(HEISENBERG) test --configuration cuda --test-threads 1 $(HEISENBERG_WORKSPACE_ARGUMENTS)
