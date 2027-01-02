PREFIX ?= $(HOME)/.local
ARCH ?= sm89
src := pkg/backend_cuda/csrc
native := $(src)/build

.PHONY: build install test clean
build:
	blood pkg fetch
ifeq ($(ARCH),gfx1151)
	cmake -S $(src) -B $(native) -DPERFUSE_ROCM=ON -DROCM_ARCH=$(ARCH) -DCMAKE_PREFIX_PATH=/opt/rocm
else ifneq ($(filter sm89 sm120,$(ARCH)),)
	cuda=$$(bash scripts/cuda.sh) && cmake -S $(src) -B $(native) -DPERFUSE_ROCM=OFF \
		-U 'PERFUSE_CU*_LIB' -U 'NVJPEG_*' -DCUDA_ROOT="$$cuda" -DCUDA_ARCH=sm_$(ARCH:sm%=%)
else
	$(error Unsupported ARCH=$(ARCH))
endif
	cmake --build $(native)
	mkdir -p build
	blood --frozen build server.main --release -o build/perfuse
	patchelf --set-rpath '$$ORIGIN/../$(native)' build/perfuse

install: build
	bash install.sh --local "$(native)" --prefix "$(DESTDIR)$(PREFIX)"

test:
	blood pkg fetch
	blood --frozen test

clean:
	rm -rf build $(native)
