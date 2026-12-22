# SPDX-License-Identifier: MIT
# Standalone Apple Silicon Metal build for pqx-metal (macOS 14+ / M1..M5 Pro, Metal 3.1 / Metal 4).
# Builds libpqx_metal.dylib + pqx_metal_cli with Apple Clang (Command Line Tools alone via runtime
# safe-math MTLDevice.newLibraryWithSource:), and also compiles utq1_kernels.metallib offline when
# the Xcode Metal Toolchain (`xcrun metal`) is installed.

METAL      := xcrun -sdk macosx metal
METALLIB   := xcrun -sdk macosx metallib
CXX        := xcrun -sdk macosx clang++

HAS_METAL_CLI := $(shell xcrun -sdk macosx --find metal >/dev/null 2>&1 && echo 1 || echo 0)

METAL_FLAGS := -std=metal3.1 -O3 -fno-fast-math -Wall -Werror
OBJCXX_FLAGS := -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Werror
FRAMEWORKS  := -framework Foundation -framework Metal -framework MetalPerformanceShaders

.PHONY: all clean metallib

ifeq ($(HAS_METAL_CLI),1)
all: utq1_kernels.metallib libpqx_metal.dylib pqx_metal_cli
else
all: libpqx_metal.dylib pqx_metal_cli
endif

metallib: utq1_kernels.metallib

utq1_kernels.air: utq1_kernels.metal
	$(METAL) $(METAL_FLAGS) -c $< -o $@

utq1_kernels.metallib: utq1_kernels.air
	$(METALLIB) $< -o $@

libpqx_metal.dylib: pqx_metal_host.mm pqx_metal.h
	$(CXX) $(OBJCXX_FLAGS) -shared -fPIC -DPQX_METAL_BUILD_DYLIB $< -o $@ $(FRAMEWORKS)

pqx_metal_cli: pqx_metal_host.mm pqx_metal.h
	$(CXX) $(OBJCXX_FLAGS) -DPQX_METAL_BUILD_CLI $< -o $@ $(FRAMEWORKS)

clean:
	rm -f utq1_kernels.air utq1_kernels.metallib libpqx_metal.dylib pqx_metal_cli
