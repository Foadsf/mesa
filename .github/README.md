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

Fully tested only on an Intel Iris Pro 5200 (Haswell GT3e) and an AMD Radeon R9 M370X (Cape Verde), Linux 7.0, December 2026: OpenCL C, SPIR-V, shared virtual
memory, SYCL and OpenMP offload, Vulkan and OpenGL compute, with every result compared to a known answer.

Not tested: Vulkan graphics or windows, conformance tests, double precision, images, other GPUs. An early version of the Vulkan part
hung the GPU once. **Save your work before you try it, and don't replace your system's Mesa with it.**

### Also tried: Intel UHD Graphics 620 (Whiskey Lake, `iris` driver)

Built with `-Dgallium-drivers=iris -Dvulkan-drivers=`, run with `RUSTICL_ENABLE=iris`, December 2026. Only `spirv: accept FPFastMathModeINTEL` matters for
this GPU: without it our SYCL test program (AdaptiveCpp) failed to build its kernel, with it the results are correct. OpenCL C and SPIR-V programs gave correct results.

Part of AdaptiveCpp's test suite was run (`develop` at the time, upstream libclc 18, not Mesa's patched one):

* **All passed:** USM, buffers, kernel invocation, atomics, fill, queues, items, reductions, extensions, `half`, relational functions, group barrier.
* **Wrong results:** `group_reduce_mul` (4 of 5 types, zeros with a local size of 25), `group_x_of_ptr_function`, `incomplete_subgroup`.
* **Crashed:** 3 accessor tests and 3 explicit copy tests.

Whether those failures come from Mesa, libclc or AdaptiveCpp was not investigated. With Intel's own driver 23.43 all of them pass on the same GPU, except
`group_x_of_ptr_function`, which crashes Intel's compiler. [OMPi](https://github.com/Foadsf/OMPi)'s OpenCL programs did not start: "Failed to create the library program".

### Older version for Ubuntu 24.04's Mesa

The tag [`haswell-opencl-25.2.8`](https://github.com/Foadsf/mesa/tree/haswell-opencl-25.2.8) has OpenCL on Haswell for Mesa 25.2.8, done in a different way: the hardware's
bounds check also catches wild and null pointers. It was tested on an Intel HD 4400 only.

### How close to Mesa's own code

Checked on 2026-12-24 against Mesa's `main` (e99b71e8): the scratch fix and the shared virtual memory apply as they are. The SPIR-V change isn't needed there: Mesa
added it itself on 2026-12-21. The Haswell change
conflicts in one build file, the Vulkan one in `radv_device.c` and `radv_physical_device.c`. None of them was built or tested on `main`.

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
