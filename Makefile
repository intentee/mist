CARGO_HOME ?= $(HOME)/.cargo
HEISENBERG ?= heisenberg
RUST_SYSROOT := $(shell rustc --print sysroot)
HEISENBERG_WORKSPACE_ARGUMENTS := --cargo-home "$(CARGO_HOME)" --sysroot "$(RUST_SYSROOT)" --workspace "$(CURDIR)"

.DELETE_ON_ERROR:

target/cuda_lint/compile_commands.json: $(wildcard mist_cuda_kernels/kernels/*) $(wildcard mist_cuda_kernels/build/*.rs) $(wildcard mist_cuda_build/src/*.rs)
	mkdir -p target/cuda_lint
	cargo run --quiet --package mist_cuda_kernels_tests --bin cuda_kernel_compilation_database --features cuda > $@

.PHONY: clippy
clippy:
	cargo clippy --workspace --all-targets -- --deny warnings

.PHONY: clippy.cuda
clippy.cuda:
	cargo clippy --workspace --all-targets --features cuda -- --deny warnings

.PHONY: fetch
fetch:
	cargo fetch

.PHONY: fmt
fmt:
	cargo fmt --all

.PHONY: fmt.check
fmt.check:
	cargo fmt --all --check

.PHONY: heisenberg.check
heisenberg.check: fetch
	$(HEISENBERG) check --configuration default --configuration cuda $(HEISENBERG_WORKSPACE_ARGUMENTS)

.PHONY: lint.cuda
lint.cuda: target/cuda_lint/compile_commands.json
	clang-tidy -p target/cuda_lint --extra-arg=--cuda-path=$(CUDA_PATH) $(wildcard mist_cuda_kernels/kernels/*.cu)

.PHONY: test
test: fetch
	$(HEISENBERG) test --configuration default $(HEISENBERG_WORKSPACE_ARGUMENTS)

.PHONY: test.cuda
test.cuda: fetch
	$(HEISENBERG) test --configuration cuda --test-threads 1 $(HEISENBERG_WORKSPACE_ARGUMENTS)
