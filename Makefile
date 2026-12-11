CARGO_HOME ?= $(HOME)/.cargo
CLANG_TIDY ?= clang-tidy
HEISENBERG ?= heisenberg
RUST_SYSROOT := $(shell rustc --print sysroot)
HEISENBERG_WORKSPACE_ARGUMENTS := --cargo-home "$(CARGO_HOME)" --sysroot "$(RUST_SYSROOT)" --workspace "$(CURDIR)"

.DELETE_ON_ERROR:

target/cuda_lint/compile_commands.json: $(wildcard */kernels/*) $(wildcard */build/*.rs) $(wildcard mist_cuda_build/src/*.rs) $(wildcard */headers/*) $(wildcard mist_cuda_projection_tile_headers/src/*.rs) $(wildcard mist_cuda_projection_tile_shapes/src/*.rs) mist_cuda_compilation_database_printer/src/main.rs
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
	$(CLANG_TIDY) -p target/cuda_lint --extra-arg=--cuda-path=$(CUDA_PATH) $(wildcard */kernels/*.cu)

.PHONY: test
test: target/fetched/Cargo.lock
	$(HEISENBERG) test --configuration default $(HEISENBERG_WORKSPACE_ARGUMENTS)

.PHONY: test.cuda
test.cuda: target/fetched/Cargo.lock
	$(HEISENBERG) test --configuration cuda --test-threads 1 $(HEISENBERG_WORKSPACE_ARGUMENTS)
