SHELL := /bin/bash
MIA ?= $(HOME)/recipes/mia-nano
PYTHON ?= $(MIA)/.venv/bin/python
CUDA_HOME ?= /usr/local/cuda
export MIA CUDA_HOME
export PATH := $(CURDIR)/.local/toolchain:$(CUDA_HOME)/bin:$(PATH)
ifneq ($(wildcard .local/clang/usr/bin/clang-18),)
export BLOOD_CC := $(CURDIR)/.local/clang/usr/bin/clang-18
export LD_LIBRARY_PATH := $(CURDIR)/.local/clang/usr/lib/aarch64-linux-gnu$(if $(LD_LIBRARY_PATH),:$(LD_LIBRARY_PATH))
endif

.PHONY: all check core smoke integration paired parity bench timings verify verify-ptx
all: core
check:
	blood pkg fetch
	blood check
	blood test
	blood lint

core: check
	mkdir -p build
	blood build -o build/nemochonk
	build/nemochonk emit > build/kernels.ptx
	blood build nemochonk --emit cdylib --emit-header build/bf.h -o build/libbf.so

smoke: core
	build/nemochonk
	build/nemochonk experts

integration:
	bash integration/build.sh

paired: integration
	python3 integration/ab_build.py

parity: integration
	$(PYTHON) tests/embedded.py
	$(PYTHON) tests/chain.py
	CHECK_ONLY=1 $(PYTHON) tests/gpu.py mx --full
	CHECK_ONLY=1 $(PYTHON) tests/rotate.py

bench: integration
	$(MAKE) timings

timings:
	$(PYTHON) tests/timings.py

verify-ptx: core
	grep -F '  build/kernels.ptx' evidence/release/binaries.sha256 | sha256sum -c -

verify:
	python3 tests/verify.py
