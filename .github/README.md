# Unofficial Mesa fork: computing on old GPUs

Mesa 26.3.3 plus five commits that let two old GPUs compute, made for a 2015 MacBook Pro (11,5) on Linux.

**This is not the Mesa project.** The code here was written almost entirely by an AI (Claude) and tested on one laptop. Mesa has strict rules for
AI-assisted contributions, so it lives here instead. Please don't report problems with this fork to Mesa, and don't submit code from it there
without following [their rules](https://docs.mesa3d.org/submittingpatches.html). The real Mesa: <https://gitlab.freedesktop.org/mesa/mesa>.

## What is added (branch `compute`)

| Commit | What it does |
|---|---|
| `winsys/radeon: set the scratch wavesize granularity` | Fixes **wrong results** and GPU faults on GFX6 and GFX7 Radeons that use the `radeon` kernel driver, when a shader needs scratch memory. Mesa 25.2 and later have this bug. |
| `winsys/radeon: shared virtual memory` | OpenCL shared virtual memory on those cards, which SYCL needs |
| `spirv: accept FPFastMathModeINTEL` | SYCL kernels from AdaptiveCpp declare it |
| `crocus, elk, rusticl: OpenCL on Haswell` | OpenCL 3.0 on Intel Haswell GPUs |
| `radv: winsys for the radeon kernel driver, compute only` | Vulkan compute on GFX6 cards without `amdgpu` |

## State

Tested only on an Intel Iris Pro 5200 (Haswell GT3e) and an AMD Radeon R9 M370X (Cape Verde), Linux 7.0, December 2026: OpenCL C, SPIR-V, shared virtual
memory, SYCL and OpenMP offload, Vulkan and OpenGL compute, with every result compared to a known answer.

Not tested: Vulkan graphics or windows, conformance tests, double precision, images, other GPUs. An early version of the Vulkan part
hung the GPU once. **Save your work before you try it, and don't replace your system's Mesa with it.**

## Build it beside your system's Mesa

```
meson setup build --prefix=$HOME/.local/opt/mesa-compute --libdir=lib -Dbuildtype=release -Dplatforms= \
  -Dgallium-drivers=crocus,radeonsi -Dvulkan-drivers=amd -Dgallium-rusticl=true -Dgallium-rusticl-enable-drivers=crocus,radeonsi \
  -Dgles1=disabled -Dgles2=disabled -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dllvm=enabled
ninja -C build install

echo $HOME/.local/opt/mesa-compute/lib/libRusticlOpenCL.so.1 > mesa.icd
OCL_ICD_VENDORS=$PWD/mesa.icd RUSTICL_ENABLE=crocus,radeonsi clinfo -l
VK_DRIVER_FILES=$HOME/.local/opt/mesa-compute/share/vulkan/icd.d/radeon_icd.x86_64.json vulkaninfo --summary
```

It isn't kept up to date automatically. The licence is Mesa's (mostly MIT).
