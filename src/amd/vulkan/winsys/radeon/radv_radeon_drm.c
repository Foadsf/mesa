/*
 * RADV on the "radeon" kernel driver (GFX6 chips that amdgpu doesn't drive).
 *
 * How this differs from the amdgpu winsys:
 *
 * - The kernel copies and checks each IB. It allows at most 16K dwords, no
 *   INDIRECT_BUFFER packets, and every ioctl carries one IB. So command
 *   buffers live in malloc'ed memory and are flattened when they are
 *   submitted. If a submission is too long, it is split after a dispatch or
 *   a draw, and the next IB starts by setting again every register the
 *   earlier ones set, because another process may run in between.
 *
 * - There are no syncobjs. A fence is a small buffer that is part of the
 *   submission; it's busy until the submission is finished. Everything goes
 *   to one ring, which runs submissions in order, so waiting for a semaphore
 *   needs nothing from the GPU beyond the cache flush RADV already emits.
 *
 * - A buffer has to be listed in each submission that may use it. All buffers
 *   of the device are listed, which is what amdgpu's "always valid" buffers do.
 *
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm-uapi/amdgpu_drm.h"
#include "drm-uapi/radeon_drm.h"

#include "tools/radv_debug.h"
#include "util/cnd_monotonic.h"
#include "util/list.h"
#include "util/os_file.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/vma.h"
#include "ac_cmdbuf.h"
#include "ac_debug.h"
#include "ac_gpu_info.h"
#include "ac_linux_drm.h"
#include "amdgfxregs.h"
#include "addrlib/src/amdgpu_asic_addr.h"
#include "radv_radeon_drm.h"
#include "radv_radeon_winsys.h"
#include "sid.h"
#include "vk_sync.h"
#include "vk_sync_dummy.h"

#define MAX_IB_DW     (16 * 1024) /* RADEON_IB_VM_MAX_SIZE */
#define IB_PAD_DW     8
#define TYPE2_NOP     0x80000000u
#define INITIAL_CS_DW (4 * 1024)

#define VA_32BIT_END (1ull << 32)
#define VA_64BIT_END (1ull << 33) /* the kernel's default VM size is 8 GB */

struct radv_radeon_drm_winsys {
   struct radeon_winsys base;
   struct radeon_info info;
   int fd;
   bool dump_ibs;

   simple_mtx_t va_lock;
   struct util_vma_heap va32;
   struct util_vma_heap va64;

   /* Protects everything below, and orders the submissions. */
   simple_mtx_t submit_lock;
   uint64_t last_seq;
   struct drm_radeon_cs_reloc *relocs; /* the first one is for the fence */
   struct radv_radeon_drm_bo **reloc_bos;
   unsigned num_relocs;
   unsigned max_relocs;
   uint32_t *ib;

   simple_mtx_t fence_pool_lock;
   struct list_head fence_pool;

   uint64_t allocated_vram;
   uint64_t allocated_vram_vis;
   uint64_t allocated_gtt;
};

struct radv_radeon_drm_bo {
   struct radeon_winsys_bo base;
   uint32_t handle;
   unsigned reloc_index;
   uint64_t va_size;
   void *cpu_map;
   bool is_userptr;
};

struct radv_radeon_fence {
   struct list_head link; /* in the pool */
   struct radv_radeon_drm_winsys *ws;
   uint32_t refcount;
   uint64_t va;
   uint32_t handle;
   uint64_t seq;
   bool done;
};

struct radv_radeon_drm_ctx {
   struct radeon_winsys_ctx *unused;
   struct radv_radeon_drm_winsys *ws;
   struct radv_radeon_fence *last_fence; /* protected by submit_lock */
};

struct radv_radeon_chunk {
   uint32_t *buf;
   unsigned cdw;
};

struct radv_radeon_drm_cs {
   struct ac_cmdbuf base;
   struct radv_radeon_drm_winsys *ws;
   enum amd_ip_type ip_type;
   VkResult status;

   /* The buffer that is being written, NULL when finalized. */
   uint32_t *current;

   struct radv_radeon_chunk *chunks;
   unsigned num_chunks;
   unsigned max_chunks;

   uint32_t *last_cp_dma_header;
};

static inline struct radv_radeon_drm_winsys *
to_ws(const struct radeon_winsys *ws)
{
   return (struct radv_radeon_drm_winsys *)ws;
}

static inline struct radv_radeon_drm_bo *
to_bo(struct radeon_winsys_bo *bo)
{
   return (struct radv_radeon_drm_bo *)bo;
}

static inline struct radv_radeon_drm_cs *
to_cs(struct ac_cmdbuf *cs)
{
   return (struct radv_radeon_drm_cs *)cs;
}

static bool
query_drm(int fd, unsigned request, void *out)
{
   struct drm_radeon_info info = {
      .request = request,
      .value = (uintptr_t)out,
   };

   return drmCommandWriteRead(fd, DRM_RADEON_INFO, &info, sizeof(info)) == 0;
}

static void
gem_close(int fd, uint32_t handle)
{
   struct drm_gem_close args = {.handle = handle};
   drmIoctl(fd, DRM_IOCTL_GEM_CLOSE, &args);
}

/* Fences */

static uint64_t va_alloc(struct radv_radeon_drm_winsys *ws, uint64_t size, uint64_t alignment, bool is_32bit,
                         uint64_t address);
static void va_free(struct radv_radeon_drm_winsys *ws, uint64_t va, uint64_t size);
static bool va_op(struct radv_radeon_drm_winsys *ws, uint32_t handle, uint64_t va, uint32_t operation);

static struct radv_radeon_fence *
fence_create(struct radv_radeon_drm_winsys *ws)
{
   struct radv_radeon_fence *fence = NULL;

   simple_mtx_lock(&ws->fence_pool_lock);
   if (!list_is_empty(&ws->fence_pool)) {
      fence = list_first_entry(&ws->fence_pool, struct radv_radeon_fence, link);
      list_del(&fence->link);
   }
   simple_mtx_unlock(&ws->fence_pool_lock);

   if (!fence) {
      /* In VRAM, because waiting for a VRAM buffer also flushes the HDP cache.
       * The CPU could read stale data from VRAM otherwise.
       */
      struct drm_radeon_gem_create args = {
         .size = 4096,
         .alignment = 4096,
         .initial_domain = RADEON_GEM_DOMAIN_VRAM,
         .flags = RADEON_GEM_NO_CPU_ACCESS,
      };

      fence = CALLOC_STRUCT(radv_radeon_fence);
      if (!fence)
         return NULL;

      if (drmCommandWriteRead(ws->fd, DRM_RADEON_GEM_CREATE, &args, sizeof(args))) {
         FREE(fence);
         return NULL;
      }
      fence->ws = ws;
      fence->handle = args.handle;

      /* Never accessed, but the kernel refuses submissions with unmapped buffers. */
      fence->va = va_alloc(ws, 4096, 4096, false, 0);
      if (!fence->va || !va_op(ws, fence->handle, fence->va, RADEON_VA_MAP)) {
         if (fence->va)
            va_free(ws, fence->va, 4096);
         gem_close(ws->fd, fence->handle);
         FREE(fence);
         return NULL;
      }
   }

   fence->refcount = 1;
   fence->seq = 0;
   fence->done = false;
   return fence;
}

static struct radv_radeon_fence *
fence_ref(struct radv_radeon_fence *fence)
{
   if (fence)
      p_atomic_inc(&fence->refcount);
   return fence;
}

static void
fence_unref(struct radv_radeon_fence *fence)
{
   if (!fence || !p_atomic_dec_zero(&fence->refcount))
      return;

   simple_mtx_lock(&fence->ws->fence_pool_lock);
   list_addtail(&fence->link, &fence->ws->fence_pool);
   simple_mtx_unlock(&fence->ws->fence_pool_lock);
}

static VkResult
fence_wait(struct radv_radeon_fence *fence, uint64_t abs_timeout_ns)
{
   const int fd = fence->ws->fd;
   int64_t sleep_us = 10;
   int r;

   if (p_atomic_read(&fence->done))
      return VK_SUCCESS;

   /* The kernel can only wait without a timeout, so poll if there is one. */
   while (abs_timeout_ns < INT64_MAX) {
      struct drm_radeon_gem_busy busy = {.handle = fence->handle};

      r = drmCommandWriteRead(fd, DRM_RADEON_GEM_BUSY, &busy, sizeof(busy));
      if (r != -EBUSY)
         break;

      const uint64_t now = os_time_get_nano();
      if (now >= abs_timeout_ns)
         return VK_TIMEOUT;

      os_time_sleep(MIN2(sleep_us, (int64_t)DIV_ROUND_UP(abs_timeout_ns - now, 1000)));
      sleep_us = MIN2(sleep_us * 2, 250);
   }

   struct drm_radeon_gem_wait_idle args = {.handle = fence->handle};
   do {
      r = drmCommandWrite(fd, DRM_RADEON_GEM_WAIT_IDLE, &args, sizeof(args));
   } while (r == -EBUSY);

   if (r) {
      fprintf(stderr, "radv/radeon: waiting for the GPU failed (%d).\n", r);
      return VK_ERROR_DEVICE_LOST;
   }

   p_atomic_set(&fence->done, true);
   return VK_SUCCESS;
}

/* Binary vk_sync on top of the fences. RADV adds timelines with vk_sync_timeline. */

struct radv_radeon_sync {
   struct vk_sync base;
   struct radv_radeon_fence *fence; /* submitted */
   bool signaled;                   /* signaled by the CPU */
};

static mtx_t sync_mutex;
static struct u_cnd_monotonic sync_cond;
static once_flag sync_once = ONCE_FLAG_INIT;

static void
sync_init_once(void)
{
   mtx_init(&sync_mutex, mtx_plain);
   u_cnd_monotonic_init(&sync_cond);
}

/* Takes over the reference to the fence. */
static void
sync_set(struct vk_sync *_sync, struct radv_radeon_fence *fence, bool signaled)
{
   struct radv_radeon_sync *sync = container_of(_sync, struct radv_radeon_sync, base);

   mtx_lock(&sync_mutex);
   struct radv_radeon_fence *old = sync->fence;
   sync->fence = fence;
   sync->signaled = signaled;
   u_cnd_monotonic_broadcast(&sync_cond);
   mtx_unlock(&sync_mutex);

   fence_unref(old);
}

static VkResult
radv_radeon_sync_init(struct vk_device *device, struct vk_sync *_sync, uint64_t initial_value)
{
   struct radv_radeon_sync *sync = container_of(_sync, struct radv_radeon_sync, base);

   sync->fence = NULL;
   sync->signaled = initial_value != 0;
   return VK_SUCCESS;
}

static void
radv_radeon_sync_finish(struct vk_device *device, struct vk_sync *sync)
{
   sync_set(sync, NULL, false);
}

static VkResult
radv_radeon_sync_signal(struct vk_device *device, struct vk_sync *sync, uint64_t value)
{
   sync_set(sync, NULL, true);
   return VK_SUCCESS;
}

static VkResult
radv_radeon_sync_reset(struct vk_device *device, struct vk_sync *sync)
{
   sync_set(sync, NULL, false);
   return VK_SUCCESS;
}

static VkResult
radv_radeon_sync_move(struct vk_device *device, struct vk_sync *dst, struct vk_sync *_src)
{
   struct radv_radeon_sync *src = container_of(_src, struct radv_radeon_sync, base);

   mtx_lock(&sync_mutex);
   struct radv_radeon_fence *fence = src->fence;
   const bool signaled = src->signaled;
   src->fence = NULL;
   src->signaled = false;
   mtx_unlock(&sync_mutex);

   sync_set(dst, fence, signaled);
   return VK_SUCCESS;
}

static VkResult
radv_radeon_sync_wait(struct vk_device *device, struct vk_sync *_sync, uint64_t wait_value,
                      enum vk_sync_wait_flags wait_flags, uint64_t abs_timeout_ns)
{
   struct radv_radeon_sync *sync = container_of(_sync, struct radv_radeon_sync, base);

   mtx_lock(&sync_mutex);
   while (!sync->signaled && !sync->fence) {
      const uint64_t now = os_time_get_nano();
      if (now >= abs_timeout_ns) {
         mtx_unlock(&sync_mutex);
         return VK_TIMEOUT;
      }

      if (abs_timeout_ns >= INT64_MAX) {
         u_cnd_monotonic_wait(&sync_cond, &sync_mutex);
      } else {
         const struct timespec ts = {
            .tv_sec = abs_timeout_ns / 1000000000,
            .tv_nsec = abs_timeout_ns % 1000000000,
         };
         u_cnd_monotonic_timedwait(&sync_cond, &sync_mutex, &ts);
      }
   }
   struct radv_radeon_fence *fence = sync->signaled ? NULL : fence_ref(sync->fence);
   mtx_unlock(&sync_mutex);

   VkResult result = VK_SUCCESS;
   if (fence && !(wait_flags & VK_SYNC_WAIT_PENDING))
      result = fence_wait(fence, abs_timeout_ns);

   fence_unref(fence);
   return result;
}

static const struct vk_sync_type radv_radeon_sync_type = {
   .size = sizeof(struct radv_radeon_sync),
   .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_GPU_WAIT | VK_SYNC_FEATURE_GPU_MULTI_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_CPU_RESET | VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_PENDING,
   .init = radv_radeon_sync_init,
   .finish = radv_radeon_sync_finish,
   .signal = radv_radeon_sync_signal,
   .reset = radv_radeon_sync_reset,
   .move = radv_radeon_sync_move,
   .wait = radv_radeon_sync_wait,
};

/* The newest fence of the waits: submissions finish in order, so it covers the others. */
static struct radv_radeon_fence *
latest_fence(struct radv_radeon_fence *latest, uint32_t wait_count, const struct vk_sync_wait *waits)
{
   for (uint32_t i = 0; i < wait_count; i++) {
      if (waits[i].sync->type == &vk_sync_dummy_type)
         continue;

      struct radv_radeon_sync *sync = container_of(waits[i].sync, struct radv_radeon_sync, base);

      mtx_lock(&sync_mutex);
      struct radv_radeon_fence *fence = fence_ref(sync->fence);
      mtx_unlock(&sync_mutex);

      if (fence && (!latest || fence->seq > latest->seq))
         SWAP(fence, latest);
      fence_unref(fence);
   }

   return latest;
}

static void
signal_syncs(struct radv_radeon_fence *fence, uint32_t signal_count, const struct vk_sync_signal *signals)
{
   for (uint32_t i = 0; i < signal_count; i++) {
      if (signals[i].sync->type != &vk_sync_dummy_type)
         sync_set(signals[i].sync, fence_ref(fence), fence == NULL);
   }
}

static VkResult
radv_radeon_copy_sync_payloads(struct vk_device *device, uint32_t wait_count, const struct vk_sync_wait *waits,
                               uint32_t signal_count, const struct vk_sync_signal *signals)
{
   struct radv_radeon_fence *fence = latest_fence(NULL, wait_count, waits);

   signal_syncs(fence, signal_count, signals);
   fence_unref(fence);
   return VK_SUCCESS;
}

/* Buffers */

static uint64_t
va_alloc(struct radv_radeon_drm_winsys *ws, uint64_t size, uint64_t alignment, bool is_32bit, uint64_t address)
{
   uint64_t va = 0;

   simple_mtx_lock(&ws->va_lock);
   if (address) {
      struct util_vma_heap *heap = address < VA_32BIT_END ? &ws->va32 : &ws->va64;
      if (util_vma_heap_alloc_addr(heap, address, size))
         va = address;
   } else {
      if (!is_32bit)
         va = util_vma_heap_alloc(&ws->va64, size, alignment);
      if (!va)
         va = util_vma_heap_alloc(&ws->va32, size, alignment);
   }
   simple_mtx_unlock(&ws->va_lock);

   return va;
}

static void
va_free(struct radv_radeon_drm_winsys *ws, uint64_t va, uint64_t size)
{
   simple_mtx_lock(&ws->va_lock);
   util_vma_heap_free(va < VA_32BIT_END ? &ws->va32 : &ws->va64, va, size);
   simple_mtx_unlock(&ws->va_lock);
}

static bool
va_op(struct radv_radeon_drm_winsys *ws, uint32_t handle, uint64_t va, uint32_t operation)
{
   struct drm_radeon_gem_va args = {
      .handle = handle,
      .operation = operation,
      .flags = RADEON_VM_PAGE_READABLE | RADEON_VM_PAGE_WRITEABLE | RADEON_VM_PAGE_SNOOPED,
      .offset = va,
   };

   const int r = drmCommandWriteRead(ws->fd, DRM_RADEON_GEM_VA, &args, sizeof(args));
   if (r || args.operation != RADEON_VA_RESULT_OK) {
      fprintf(stderr, "radv/radeon: address operation %u failed at 0x%" PRIx64 " (%d, %u).\n", operation, va, r,
              args.operation);
      return false;
   }
   return true;
}

static void
account_bo(struct radv_radeon_drm_winsys *ws, const struct radv_radeon_drm_bo *bo, bool add)
{
   const int64_t size = add ? (int64_t)bo->va_size : -(int64_t)bo->va_size;

   if (!(bo->base.initial_domain & RADEON_DOMAIN_VRAM))
      p_atomic_add(&ws->allocated_gtt, size);
   else if (bo->base.vram_no_cpu_access)
      p_atomic_add(&ws->allocated_vram, size);
   else
      p_atomic_add(&ws->allocated_vram_vis, size);
}

/* Give a new GEM buffer an address and add it to the list of all buffers. Closes it on failure. */
static VkResult
bo_finish_create(struct radv_radeon_drm_winsys *ws, struct radv_radeon_drm_bo *bo, uint64_t alignment, bool is_32bit,
                 uint64_t address)
{
   VkResult result = address ? VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;

   if (bo->va_size >= ws->info.pte_fragment_size)
      alignment = MAX2(alignment, ws->info.pte_fragment_size);

   bo->base.va = va_alloc(ws, bo->va_size, MAX2(alignment, 4096), is_32bit, address);
   if (!bo->base.va)
      goto fail;

   if (!va_op(ws, bo->handle, bo->base.va, RADEON_VA_MAP)) {
      result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      goto fail_va;
   }

   simple_mtx_lock(&ws->submit_lock);
   if (ws->num_relocs == ws->max_relocs) {
      const unsigned max = ws->max_relocs * 2;
      void *relocs = realloc(ws->relocs, max * sizeof(*ws->relocs));
      if (relocs)
         ws->relocs = relocs;
      void *bos = realloc(ws->reloc_bos, max * sizeof(*ws->reloc_bos));
      if (bos)
         ws->reloc_bos = bos;
      if (!relocs || !bos) {
         simple_mtx_unlock(&ws->submit_lock);
         va_op(ws, bo->handle, bo->base.va, RADEON_VA_UNMAP);
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail_va;
      }
      ws->max_relocs = max;
   }

   const uint32_t domain =
      bo->base.initial_domain & RADEON_DOMAIN_VRAM ? RADEON_GEM_DOMAIN_VRAM : RADEON_GEM_DOMAIN_GTT;

   bo->reloc_index = ws->num_relocs++;
   ws->reloc_bos[bo->reloc_index] = bo;
   ws->relocs[bo->reloc_index] = (struct drm_radeon_cs_reloc){
      .handle = bo->handle,
      .read_domains = domain,
      .write_domain = domain,
      .flags = 8, /* priority, 0-15 */
   };
   simple_mtx_unlock(&ws->submit_lock);

   /* It's in every submission, so RADV doesn't have to list it. */
   bo->base.is_local = true;
   bo->base.obj_id = bo->handle;
   account_bo(ws, bo, true);
   return VK_SUCCESS;

fail_va:
   va_free(ws, bo->base.va, bo->va_size);
fail:
   gem_close(ws->fd, bo->handle);
   return result;
}

static VkResult
radv_radeon_bo_create(struct radeon_winsys *_ws, uint64_t size, unsigned alignment, enum radeon_bo_domain domain,
                      enum radeon_bo_flag flags, unsigned priority, uint64_t address, struct radeon_winsys_bo **out_bo)
{
   struct radv_radeon_drm_winsys *ws = to_ws(_ws);

   *out_bo = NULL;

   /* No sparse memory; it isn't advertised either. */
   if ((flags & RADEON_FLAG_VIRTUAL) || !(domain & RADEON_DOMAIN_VRAM_GTT))
      return VK_ERROR_FEATURE_NOT_PRESENT;

   struct radv_radeon_drm_bo *bo = CALLOC_STRUCT(radv_radeon_drm_bo);
   if (!bo)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   bo->base.size = size;
   bo->base.initial_domain = domain;
   bo->base.vram_no_cpu_access = (domain & RADEON_DOMAIN_VRAM) && (flags & RADEON_FLAG_NO_CPU_ACCESS);
   bo->va_size = align64(size, 4096) + (flags & RADEON_FLAG_VM_PAD_1PAGE ? 4096 : 0);

   struct drm_radeon_gem_create args = {
      .size = bo->va_size,
      .alignment = MAX2(alignment, 4096),
      .initial_domain = domain & RADEON_DOMAIN_VRAM ? RADEON_GEM_DOMAIN_VRAM : RADEON_GEM_DOMAIN_GTT,
   };

   if (flags & RADEON_FLAG_CPU_ACCESS)
      args.flags |= RADEON_GEM_CPU_ACCESS;
   if (flags & RADEON_FLAG_NO_CPU_ACCESS)
      args.flags |= RADEON_GEM_NO_CPU_ACCESS;
   if (flags & RADEON_FLAG_GTT_WC)
      args.flags |= RADEON_GEM_GTT_WC;

   const int r = drmCommandWriteRead(ws->fd, DRM_RADEON_GEM_CREATE, &args, sizeof(args));
   if (r) {
      fprintf(stderr, "radv/radeon: failed to allocate %" PRIu64 " bytes in domain %u (%d).\n", size, domain, r);
      FREE(bo);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   bo->handle = args.handle;

   const VkResult result = bo_finish_create(ws, bo, alignment, flags & RADEON_FLAG_32BIT, address);
   if (result != VK_SUCCESS) {
      FREE(bo);
      return result;
   }

   *out_bo = &bo->base;
   return VK_SUCCESS;
}

static void
radv_radeon_bo_destroy(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo)
{
   struct radv_radeon_drm_winsys *ws = to_ws(_ws);
   struct radv_radeon_drm_bo *bo = to_bo(_bo);

   simple_mtx_lock(&ws->submit_lock);
   const unsigned last = --ws->num_relocs;
   if (bo->reloc_index != last) {
      ws->relocs[bo->reloc_index] = ws->relocs[last];
      ws->reloc_bos[bo->reloc_index] = ws->reloc_bos[last];
      ws->reloc_bos[bo->reloc_index]->reloc_index = bo->reloc_index;
   }
   simple_mtx_unlock(&ws->submit_lock);

   if (bo->cpu_map && !bo->is_userptr)
      munmap(bo->cpu_map, bo->base.size);

   account_bo(ws, bo, false);
   va_op(ws, bo->handle, bo->base.va, RADEON_VA_UNMAP);
   gem_close(ws->fd, bo->handle);
   va_free(ws, bo->base.va, bo->va_size);
   FREE(bo);
}

static void *
bo_mmap(struct radv_radeon_drm_winsys *ws, const struct radv_radeon_drm_bo *bo, void *fixed_addr)
{
   struct drm_radeon_gem_mmap args = {
      .handle = bo->handle,
      .size = bo->base.size,
   };

   if (drmCommandWriteRead(ws->fd, DRM_RADEON_GEM_MMAP, &args, sizeof(args)))
      return NULL;

   void *map = mmap(fixed_addr, bo->base.size, PROT_READ | PROT_WRITE, MAP_SHARED | (fixed_addr ? MAP_FIXED : 0),
                    ws->fd, args.addr_ptr);
   return map == MAP_FAILED ? NULL : map;
}

static void *
radv_radeon_bo_map(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo, bool use_fixed_addr, void *fixed_addr)
{
   struct radv_radeon_drm_bo *bo = to_bo(_bo);

   if (bo->cpu_map && !use_fixed_addr)
      return bo->cpu_map;

   bo->cpu_map = bo_mmap(to_ws(_ws), bo, use_fixed_addr ? fixed_addr : NULL);
   return bo->cpu_map;
}

static void
radv_radeon_bo_unmap(struct radeon_winsys *_ws, struct radeon_winsys_bo *_bo, bool replace)
{
   struct radv_radeon_drm_bo *bo = to_bo(_bo);

   if (!bo->cpu_map || bo->is_userptr)
      return;

   if (replace)
      (void)mmap(bo->cpu_map, bo->base.size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
   else
      munmap(bo->cpu_map, bo->base.size);
   bo->cpu_map = NULL;
}

static VkResult
radv_radeon_bo_from_ptr(struct radeon_winsys *_ws, void *pointer, uint64_t size, unsigned priority,
                        struct radeon_winsys_bo **out_bo)
{
   struct radv_radeon_drm_winsys *ws = to_ws(_ws);
   struct drm_radeon_gem_userptr args = {
      .addr = (uintptr_t)pointer,
      .size = align64(size, 4096),
      .flags = RADEON_GEM_USERPTR_ANONONLY | RADEON_GEM_USERPTR_REGISTER | RADEON_GEM_USERPTR_VALIDATE,
   };

   *out_bo = NULL;

   struct radv_radeon_drm_bo *bo = CALLOC_STRUCT(radv_radeon_drm_bo);
   if (!bo)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   if (drmCommandWriteRead(ws->fd, DRM_RADEON_GEM_USERPTR, &args, sizeof(args))) {
      FREE(bo);
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   }

   bo->handle = args.handle;
   bo->base.size = size;
   bo->base.initial_domain = RADEON_DOMAIN_GTT;
   bo->va_size = args.size;
   bo->cpu_map = pointer;
   bo->is_userptr = true;

   const VkResult result = bo_finish_create(ws, bo, 4096, false, 0);
   if (result != VK_SUCCESS) {
      FREE(bo);
      return result;
   }

   *out_bo = &bo->base;
   return VK_SUCCESS;
}

/* Sharing buffers with other processes or devices isn't supported. */
static VkResult
radv_radeon_bo_from_fd(struct radeon_winsys *ws, int fd, unsigned priority, struct radeon_winsys_bo **out_bo,
                       uint64_t *alloc_size)
{
   *out_bo = NULL;
   return VK_ERROR_INVALID_EXTERNAL_HANDLE;
}

static bool
radv_radeon_bo_get_fd(struct radeon_winsys *ws, struct radeon_winsys_bo *bo, int *fd)
{
   return drmPrimeHandleToFD(to_ws(ws)->fd, to_bo(bo)->handle, DRM_CLOEXEC | DRM_RDWR, fd) == 0;
}

static bool
radv_radeon_bo_get_flags_from_fd(struct radeon_winsys *ws, int fd, enum radeon_bo_domain *domains,
                                 enum radeon_bo_flag *flags)
{
   return false;
}

static void
radv_radeon_bo_set_metadata(struct radeon_winsys *ws, struct radeon_winsys_bo *bo, struct radeon_bo_metadata *md)
{
}

static void
radv_radeon_bo_get_metadata(struct radeon_winsys *ws, struct radeon_winsys_bo *bo, struct radeon_bo_metadata *md)
{
   memset(md, 0, sizeof(*md));
}

static VkResult
radv_radeon_bo_virtual_bind(struct radeon_winsys *ws, struct radeon_winsys_bo *parent, uint64_t offset, uint64_t size,
                            struct radeon_winsys_bo *bo, uint64_t bo_offset)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

static VkResult
radv_radeon_bo_make_resident(struct radeon_winsys *ws, struct radeon_winsys_bo *bo, bool resident)
{
   return VK_SUCCESS; /* always is */
}

static bool
radv_radeon_bo_wait_for_idle(struct radeon_winsys *ws, struct radeon_winsys_bo *bo)
{
   struct drm_radeon_gem_wait_idle args = {.handle = to_bo(bo)->handle};
   int r;

   do {
      r = drmCommandWrite(to_ws(ws)->fd, DRM_RADEON_GEM_WAIT_IDLE, &args, sizeof(args));
   } while (r == -EBUSY);

   return r == 0;
}

/* Contexts */

static VkResult
radv_radeon_ctx_create(struct radeon_winsys *ws, enum radeon_ctx_priority priority, struct radeon_winsys_ctx **out_ctx)
{
   struct radv_radeon_drm_ctx *ctx = CALLOC_STRUCT(radv_radeon_drm_ctx);
   if (!ctx)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   ctx->ws = to_ws(ws);
   *out_ctx = (struct radeon_winsys_ctx *)ctx;
   return VK_SUCCESS;
}

static bool
radv_radeon_ctx_wait_idle(struct radeon_winsys_ctx *_ctx, enum amd_ip_type ip_type, int ring_index)
{
   struct radv_radeon_drm_ctx *ctx = (struct radv_radeon_drm_ctx *)_ctx;

   simple_mtx_lock(&ctx->ws->submit_lock);
   struct radv_radeon_fence *fence = fence_ref(ctx->last_fence);
   simple_mtx_unlock(&ctx->ws->submit_lock);

   const bool idle = !fence || fence_wait(fence, UINT64_MAX) == VK_SUCCESS;
   fence_unref(fence);
   return idle;
}

static void
radv_radeon_ctx_destroy(struct radeon_winsys_ctx *_ctx)
{
   struct radv_radeon_drm_ctx *ctx = (struct radv_radeon_drm_ctx *)_ctx;

   radv_radeon_ctx_wait_idle(_ctx, AMD_IP_GFX, 0);
   fence_unref(ctx->last_fence);
   FREE(ctx);
}

static int
radv_radeon_ctx_set_pstate(struct radeon_winsys_ctx *ctx, uint32_t pstate, uint64_t timeout)
{
   return -ENOSYS;
}

/* Command streams */

static enum radeon_bo_domain
radv_radeon_cs_domain(const struct radeon_winsys *ws)
{
   return RADEON_DOMAIN_GTT;
}

static bool
cs_new_buffer(struct radv_radeon_drm_cs *cs, unsigned num_dw)
{
   cs->current = malloc(num_dw * 4);
   if (!cs->current)
      return false;

   cs->base.buf = cs->current;
   cs->base.cdw = 0;
   cs->base.reserved_dw = 0;
   cs->base.max_dw = num_dw;
   cs->last_cp_dma_header = NULL;
   return true;
}

static bool
cs_push_chunk(struct radv_radeon_drm_cs *cs)
{
   if (cs->num_chunks == cs->max_chunks) {
      const unsigned max = MAX2(4, cs->max_chunks * 2);
      struct radv_radeon_chunk *chunks = realloc(cs->chunks, max * sizeof(*chunks));
      if (!chunks) {
         cs->status = VK_ERROR_OUT_OF_HOST_MEMORY;
         return false;
      }
      cs->chunks = chunks;
      cs->max_chunks = max;
   }

   cs->chunks[cs->num_chunks++] = (struct radv_radeon_chunk){.buf = cs->current, .cdw = cs->base.cdw};
   cs->current = NULL;
   return true;
}

static struct ac_cmdbuf *
radv_radeon_cs_create(struct radeon_winsys *ws, enum amd_ip_type ip_type, bool is_secondary)
{
   struct radv_radeon_drm_cs *cs = CALLOC_STRUCT(radv_radeon_drm_cs);
   if (!cs)
      return NULL;

   cs->ws = to_ws(ws);
   cs->ip_type = ip_type;
   if (!cs_new_buffer(cs, INITIAL_CS_DW)) {
      FREE(cs);
      return NULL;
   }
   return &cs->base;
}

static void
radv_radeon_cs_destroy(struct ac_cmdbuf *_cs)
{
   struct radv_radeon_drm_cs *cs = to_cs(_cs);

   for (unsigned i = 0; i < cs->num_chunks; i++)
      free(cs->chunks[i].buf);
   free(cs->chunks);
   free(cs->current);
   FREE(cs);
}

static void
radv_radeon_cs_reset(struct ac_cmdbuf *_cs)
{
   struct radv_radeon_drm_cs *cs = to_cs(_cs);

   /* Keep the last buffer, it's the largest. */
   if (!cs->current)
      cs->current = cs->chunks[--cs->num_chunks].buf;
   for (unsigned i = 0; i < cs->num_chunks; i++)
      free(cs->chunks[i].buf);
   cs->num_chunks = 0;

   cs->base.buf = cs->current;
   cs->base.cdw = 0;
   cs->base.reserved_dw = 0;
   cs->status = VK_SUCCESS;
   cs->last_cp_dma_header = NULL;
}

static VkResult
radv_radeon_cs_finalize(struct ac_cmdbuf *_cs)
{
   struct radv_radeon_drm_cs *cs = to_cs(_cs);

   cs_push_chunk(cs);
   return cs->status;
}

static void
radv_radeon_cs_grow(struct ac_cmdbuf *_cs, size_t min_size)
{
   struct radv_radeon_drm_cs *cs = to_cs(_cs);

   if (cs->status != VK_SUCCESS) {
      cs->base.cdw = 0;
      return;
   }

   const unsigned num_dw = MAX2(min_size, MIN2(cs->base.max_dw * 2, 1024 * 1024));
   uint32_t *old = cs->current;

   if (cs_push_chunk(cs) && cs_new_buffer(cs, num_dw))
      return;

   /* Out of memory: keep writing over the old buffer. */
   if (!old)
      return;
   if (cs->num_chunks && cs->chunks[cs->num_chunks - 1].buf == old)
      cs->num_chunks--;
   cs->current = old;
   cs->base.buf = old;
   cs->base.cdw = 0;
   cs->status = VK_ERROR_OUT_OF_HOST_MEMORY;
}

static void
cs_append(struct radv_radeon_drm_cs *cs, const uint32_t *dw, unsigned num_dw)
{
   if (cs->base.cdw + num_dw > cs->base.max_dw)
      radv_radeon_cs_grow(&cs->base, num_dw);
   if (cs->status != VK_SUCCESS)
      return;

   memcpy(cs->base.buf + cs->base.cdw, dw, num_dw * 4);
   cs->base.cdw += num_dw;
   cs->base.reserved_dw = MAX2(cs->base.reserved_dw, cs->base.cdw);
}

static bool
radv_radeon_cs_chain(struct ac_cmdbuf *cs, struct ac_cmdbuf *next_cs, bool pre_ena)
{
   return false;
}

static void
radv_radeon_cs_unchain(struct ac_cmdbuf *cs)
{
}

static void
radv_radeon_cs_set_last_cp_dma_header(struct ac_cmdbuf *cs, uint32_t *ib_ptr)
{
   to_cs(cs)->last_cp_dma_header = ib_ptr;
}

static uint32_t *
radv_radeon_cs_get_last_cp_dma_header(struct ac_cmdbuf *cs)
{
   return to_cs(cs)->last_cp_dma_header;
}

static void
radv_radeon_cs_add_buffer(struct ac_cmdbuf *cs, struct radeon_winsys_bo *bo)
{
   /* Every buffer is in every submission. */
}

static void
radv_radeon_cs_execute_secondary(struct ac_cmdbuf *_parent, struct ac_cmdbuf *_child, bool allow_ib2)
{
   struct radv_radeon_drm_cs *parent = to_cs(_parent);
   struct radv_radeon_drm_cs *child = to_cs(_child);

   if (parent->status != VK_SUCCESS || child->status != VK_SUCCESS)
      return;

   for (unsigned i = 0; i < child->num_chunks; i++)
      cs_append(parent, child->chunks[i].buf, child->chunks[i].cdw);
}

static void
radv_radeon_cs_execute_ib(struct ac_cmdbuf *_cs, struct radeon_winsys_bo *_bo, const uint64_t va, const uint32_t cdw,
                          const bool predicate)
{
   struct radv_radeon_drm_cs *cs = to_cs(_cs);

   if (cs->status != VK_SUCCESS)
      return;

   /* The kernel doesn't allow INDIRECT_BUFFER, so copy the commands. That's
    * impossible if the GPU writes them, but nothing that needs it is advertised.
    */
   uint32_t *map = _bo && !predicate ? bo_mmap(cs->ws, to_bo(_bo), NULL) : NULL;
   if (!map) {
      fprintf(stderr, "radv/radeon: can't execute an indirect buffer.\n");
      cs->status = VK_ERROR_FEATURE_NOT_PRESENT;
      return;
   }

   cs_append(cs, map, cdw);
   munmap(map, _bo->size);
}

static void
radv_radeon_cs_chain_dgc_ib(struct ac_cmdbuf *_cs, uint64_t va, uint32_t cdw, uint64_t trailer_va, const bool predicate)
{
   radv_radeon_cs_execute_ib(_cs, NULL, va, cdw, predicate);
}

static void
radv_radeon_cs_pad(struct ac_cmdbuf *cs, unsigned leave_dw_space)
{
   /* The IBs are padded when they are submitted. */
}

static void
radv_radeon_cs_dump(struct ac_cmdbuf *_cs, FILE *file, const int *trace_ids, int trace_id_count,
                    enum radv_cs_dump_type type)
{
   struct radv_radeon_drm_cs *cs = to_cs(_cs);

   if (type == RADV_CS_DUMP_TYPE_CTX_ROLLS)
      return;

   for (unsigned i = 0; i < cs->num_chunks; i++) {
      struct ac_ib_parser parser = {
         .f = file,
         .ib = cs->chunks[i].buf,
         .num_dw = cs->chunks[i].cdw,
         .trace_ids = trace_ids,
         .trace_id_count = trace_id_count,
         .gfx_level = cs->ws->info.gfx_level,
         .family = cs->ws->info.family,
         .ip_type = cs->ip_type,
      };
      ac_parse_ib(&parser, "radv/radeon");
   }
}

static void
radv_radeon_cs_annotate(struct ac_cmdbuf *cs, const char *annotation)
{
}

/* Submission */

/* What the commands so far have set, to set it again when an IB has to be split. */
struct state_shadow {
   uint32_t config[(SI_CONFIG_REG_END - SI_CONFIG_REG_OFFSET) / 4];
   uint32_t context[(SI_CONTEXT_REG_END - SI_CONTEXT_REG_OFFSET) / 4];
   uint32_t sh[(SI_SH_REG_END - SI_SH_REG_OFFSET) / 4];
   BITSET_DECLARE(config_set, (SI_CONFIG_REG_END - SI_CONFIG_REG_OFFSET) / 4);
   BITSET_DECLARE(context_set, (SI_CONTEXT_REG_END - SI_CONTEXT_REG_OFFSET) / 4);
   BITSET_DECLARE(sh_set, (SI_SH_REG_END - SI_SH_REG_OFFSET) / 4);
   BITSET_DECLARE(sh_compute, (SI_SH_REG_END - SI_SH_REG_OFFSET) / 4); /* set with the compute bit */

   /* State that isn't in registers: the last packet of each kind. */
   uint32_t packets[8][8];
   unsigned packet_dw[8];
};

static int
state_packet_slot(unsigned opcode)
{
   switch (opcode) {
   case PKT3_CONTEXT_CONTROL:
      return 0;
   case PKT3_INDEX_TYPE:
      return 1;
   case PKT3_INDEX_BASE:
      return 2;
   case PKT3_INDEX_BUFFER_SIZE:
      return 3;
   case PKT3_NUM_INSTANCES:
      return 4;
   case PKT3_SET_PREDICATION:
      return 5;
   default:
      return -1;
   }
}

static void
shadow_packet(struct state_shadow *shadow, const uint32_t *dw, unsigned num_dw)
{
   const unsigned opcode = PKT3_IT_OPCODE_G(dw[0]);
   const unsigned count = num_dw - 2;
   uint32_t *values;
   BITSET_WORD *set;
   unsigned max;

   switch (opcode) {
   case PKT3_SET_CONFIG_REG:
      values = shadow->config;
      set = shadow->config_set;
      max = ARRAY_SIZE(shadow->config);
      break;
   case PKT3_SET_CONTEXT_REG:
      values = shadow->context;
      set = shadow->context_set;
      max = ARRAY_SIZE(shadow->context);
      break;
   case PKT3_SET_SH_REG:
      values = shadow->sh;
      set = shadow->sh_set;
      max = ARRAY_SIZE(shadow->sh);
      break;
   case PKT3_SET_BASE: {
      /* One slot per base index: DISPATCH_INDIRECT and DRAW_INDIRECT use index 1. */
      if (num_dw <= 8) {
         const unsigned slot = dw[0] & PKT3_SHADER_TYPE_S(1) ? 7 : 6;
         memcpy(shadow->packets[slot], dw, num_dw * 4);
         shadow->packet_dw[slot] = num_dw;
      }
      return;
   }
   default: {
      const int slot = state_packet_slot(opcode);
      if (slot >= 0 && num_dw <= 8) {
         memcpy(shadow->packets[slot], dw, num_dw * 4);
         shadow->packet_dw[slot] = num_dw;
      }
      return;
   }
   }

   const unsigned first = dw[1] & 0xffff;
   for (unsigned i = 0; i < count && first + i < max; i++) {
      values[first + i] = dw[2 + i];
      BITSET_SET(set, first + i);
      if (opcode == PKT3_SET_SH_REG) {
         if (dw[0] & PKT3_SHADER_TYPE_S(1))
            BITSET_SET(shadow->sh_compute, first + i);
         else
            BITSET_CLEAR(shadow->sh_compute, first + i);
      }
   }
}

static unsigned
replay_regs(uint32_t *ib, unsigned cdw, unsigned opcode, const uint32_t *values, const BITSET_WORD *set,
            const BITSET_WORD *compute, unsigned num)
{
   for (unsigned i = 0; i < num;) {
      if (!BITSET_TEST(set, i)) {
         i++;
         continue;
      }

      const bool is_compute = compute && BITSET_TEST(compute, i);
      unsigned end = i + 1;
      while (end < num && BITSET_TEST(set, end) && (compute && BITSET_TEST(compute, end)) == is_compute)
         end++;

      ib[cdw++] = PKT3(opcode, end - i, 0) | PKT3_SHADER_TYPE_S(is_compute);
      ib[cdw++] = i;
      memcpy(&ib[cdw], &values[i], (end - i) * 4);
      cdw += end - i;
      i = end;
   }
   return cdw;
}

static unsigned
replay_state(const struct state_shadow *shadow, uint32_t *ib)
{
   unsigned cdw = 0;

   for (unsigned i = 0; i < ARRAY_SIZE(shadow->packets); i++) {
      memcpy(&ib[cdw], shadow->packets[i], shadow->packet_dw[i] * 4);
      cdw += shadow->packet_dw[i];
   }

   cdw = replay_regs(ib, cdw, PKT3_SET_CONFIG_REG, shadow->config, shadow->config_set, NULL,
                     ARRAY_SIZE(shadow->config));
   cdw = replay_regs(ib, cdw, PKT3_SET_CONTEXT_REG, shadow->context, shadow->context_set, NULL,
                     ARRAY_SIZE(shadow->context));
   return replay_regs(ib, cdw, PKT3_SET_SH_REG, shadow->sh, shadow->sh_set, shadow->sh_compute,
                      ARRAY_SIZE(shadow->sh));
}

/* Registers may be loaded from memory right before one of these, which the
 * shadow can't see. After it, that state is no longer needed.
 */
static bool
is_split_point(unsigned opcode)
{
   switch (opcode) {
   case PKT3_DISPATCH_DIRECT:
   case PKT3_DISPATCH_INDIRECT:
   case PKT3_DRAW_INDIRECT:
   case PKT3_DRAW_INDEX_INDIRECT:
   case PKT3_DRAW_INDEX_2:
   case PKT3_DRAW_INDEX_AUTO:
   case PKT3_DRAW_INDIRECT_MULTI:
   case PKT3_DRAW_INDEX_INDIRECT_MULTI:
   case PKT3_DRAW_INDEX_OFFSET_2:
      return true;
   default:
      return false;
   }
}

/* Called with submit_lock held. */
static VkResult
submit_ib(struct radv_radeon_drm_winsys *ws, uint32_t *ib, unsigned cdw, struct radv_radeon_fence *fence)
{
   while (cdw % IB_PAD_DW)
      ib[cdw++] = TYPE2_NOP;

   ws->relocs[0] = (struct drm_radeon_cs_reloc){
      .handle = fence->handle,
      .read_domains = RADEON_GEM_DOMAIN_VRAM,
      .write_domain = RADEON_GEM_DOMAIN_VRAM,
   };

   uint32_t flags[2] = {RADEON_CS_KEEP_TILING_FLAGS | RADEON_CS_USE_VM, RADEON_CS_RING_GFX};
   struct drm_radeon_cs_chunk chunks[3] = {
      {.chunk_id = RADEON_CHUNK_ID_IB, .length_dw = cdw, .chunk_data = (uintptr_t)ib},
      {.chunk_id = RADEON_CHUNK_ID_RELOCS,
       .length_dw = ws->num_relocs * sizeof(ws->relocs[0]) / 4,
       .chunk_data = (uintptr_t)ws->relocs},
      {.chunk_id = RADEON_CHUNK_ID_FLAGS, .length_dw = 2, .chunk_data = (uintptr_t)flags},
   };
   uint64_t chunk_ptrs[3] = {(uintptr_t)&chunks[0], (uintptr_t)&chunks[1], (uintptr_t)&chunks[2]};
   struct drm_radeon_cs args = {.num_chunks = 3, .chunks = (uintptr_t)chunk_ptrs};

   /* Debugging aid: append the commands to a file; with RADV_RADEON_NOSUBMIT nothing reaches the GPU. */
   const char *dump = getenv("RADV_RADEON_DUMP");
   if (dump) {
      FILE *f = fopen(dump, "ab");
      if (f) {
         fwrite(&cdw, 4, 1, f);
         fwrite(ib, 4, cdw, f);
         fclose(f);
      }
   }
   if (getenv("RADV_RADEON_NOSUBMIT"))
      return VK_SUCCESS;

   const int r = drmCommandWriteRead(ws->fd, DRM_RADEON_CS, &args, sizeof(args));
   if (r == -ENOMEM) {
      fprintf(stderr, "radv/radeon: not enough memory for the submission.\n");
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   } else if (r) {
      fprintf(stderr, "radv/radeon: the kernel rejected a submission (%d), see dmesg.\n", r);
      return VK_ERROR_DEVICE_LOST;
   }
   return VK_SUCCESS;
}

struct flattener {
   struct radv_radeon_drm_winsys *ws;
   struct radv_radeon_fence *fence;
   struct state_shadow *shadow;
   unsigned cdw;       /* in ws->ib */
   unsigned split_cdw; /* the last good place to split, 0 if there is none */
   struct state_shadow *split_shadow;
};

static VkResult
flatten_chunk(struct flattener *f, const uint32_t *dw, unsigned num_dw)
{
   uint32_t *ib = f->ws->ib;

   for (unsigned i = 0; i < num_dw;) {
      const unsigned type = PKT_TYPE_G(dw[i]);
      unsigned size = 1;

      if (type == 3)
         size = PKT_COUNT_G(dw[i]) + 2;
      else if (type != 2)
         size = 0;

      if (!size || i + size > num_dw || size > MAX_IB_DW / 2) {
         fprintf(stderr, "radv/radeon: bad packet 0x%08x in the command stream.\n", dw[i]);
         return VK_ERROR_DEVICE_LOST;
      }

      if (type == 2) {
         i++;
         continue;
      }

      if (f->cdw + size > MAX_IB_DW - IB_PAD_DW) {
         /* Submit up to the split point, then set the state again and continue
          * with the rest.
          */
         const unsigned split = f->split_cdw ? f->split_cdw : f->cdw;
         const struct state_shadow *state = f->split_cdw ? f->split_shadow : f->shadow;
         const unsigned rest = f->cdw - split;

         uint32_t *tail = malloc(MAX2(rest, 1) * 4);
         uint32_t *replay = malloc(sizeof(*state) * 2);
         if (!tail || !replay) {
            free(tail);
            free(replay);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
         memcpy(tail, ib + split, rest * 4);
         const unsigned replay_dw = replay_state(state, replay);

         VkResult result = submit_ib(f->ws, ib, split, f->fence);
         if (result == VK_SUCCESS && replay_dw + rest + size > MAX_IB_DW - IB_PAD_DW) {
            fprintf(stderr, "radv/radeon: can't split the command stream.\n");
            result = VK_ERROR_DEVICE_LOST;
         }
         if (result == VK_SUCCESS) {
            memcpy(ib, replay, replay_dw * 4);
            memcpy(ib + replay_dw, tail, rest * 4);
            f->cdw = replay_dw + rest;
            f->split_cdw = 0;
         }
         free(tail);
         free(replay);
         if (result != VK_SUCCESS)
            return result;
      }

      memcpy(ib + f->cdw, dw + i, size * 4);
      f->cdw += size;
      shadow_packet(f->shadow, dw + i, size);

      /* Copying the state is slow, so only look for a place near the end. */
      if (f->cdw > MAX_IB_DW * 3 / 4 && is_split_point(PKT3_IT_OPCODE_G(dw[i]))) {
         f->split_cdw = f->cdw;
         memcpy(f->split_shadow, f->shadow, sizeof(*f->shadow));
      }

      i += size;
   }

   return VK_SUCCESS;
}

static VkResult
flatten_cs_array(struct flattener *f, struct ac_cmdbuf **cs_array, unsigned count)
{
   for (unsigned i = 0; i < count; i++) {
      struct radv_radeon_drm_cs *cs = to_cs(cs_array[i]);

      if (cs->status != VK_SUCCESS)
         return cs->status;
      if (f->ws->dump_ibs)
         radv_radeon_cs_dump(&cs->base, stderr, NULL, 0, RADV_CS_DUMP_TYPE_MAIN_IBS);

      for (unsigned j = 0; j < cs->num_chunks; j++) {
         const VkResult result = flatten_chunk(f, cs->chunks[j].buf, cs->chunks[j].cdw);
         if (result != VK_SUCCESS)
            return result;
      }
   }
   return VK_SUCCESS;
}

static VkResult
radv_radeon_cs_submit(struct radeon_winsys_ctx *_ctx, const struct radv_winsys_submit_info *submit, uint32_t wait_count,
                      const struct vk_sync_wait *waits, uint32_t signal_count, const struct vk_sync_signal *signals)
{
   struct radv_radeon_drm_ctx *ctx = (struct radv_radeon_drm_ctx *)_ctx;
   struct radv_radeon_drm_winsys *ws = ctx->ws;

   if (!submit->cs_count) {
      simple_mtx_lock(&ws->submit_lock);
      struct radv_radeon_fence *fence = fence_ref(ctx->last_fence);
      simple_mtx_unlock(&ws->submit_lock);

      fence = latest_fence(fence, wait_count, waits);
      signal_syncs(fence, signal_count, signals);
      fence_unref(fence);
      return VK_SUCCESS;
   }

   struct state_shadow *shadows = calloc(2, sizeof(*shadows));
   struct flattener f = {
      .ws = ws,
      .fence = fence_create(ws),
      .shadow = shadows,
      .split_shadow = shadows + 1,
   };
   if (!shadows || !f.fence) {
      free(shadows);
      fence_unref(f.fence);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   simple_mtx_lock(&ws->submit_lock);

   /* The continue preamble is for submissions that are split between command
    * buffers. Setting the state again covers that here.
    */
   VkResult result = flatten_cs_array(&f, submit->initial_preamble_cs, submit->initial_preamble_count);
   if (result == VK_SUCCESS)
      result = flatten_cs_array(&f, submit->cs_array, submit->cs_count);
   if (result == VK_SUCCESS)
      result = flatten_cs_array(&f, submit->postamble_cs, submit->postamble_count);
   if (result == VK_SUCCESS) {
      if (!f.cdw)
         ws->ib[f.cdw++] = TYPE2_NOP;
      result = submit_ib(ws, ws->ib, f.cdw, f.fence);
   }

   if (result == VK_SUCCESS) {
      f.fence->seq = ++ws->last_seq;
      SWAP(ctx->last_fence, f.fence);
      fence_unref(f.fence);
      f.fence = fence_ref(ctx->last_fence);
   }
   simple_mtx_unlock(&ws->submit_lock);

   if (result == VK_SUCCESS)
      signal_syncs(f.fence, signal_count, signals);

   fence_unref(f.fence);
   free(shadows);
   return result;
}

/* The device */

static uint64_t
radv_radeon_query_value(struct radeon_winsys *_ws, enum radeon_value_id value)
{
   struct radv_radeon_drm_winsys *ws = to_ws(_ws);
   uint64_t v = 0;

   switch (value) {
   case RADEON_ALLOCATED_VRAM:
      return ws->allocated_vram;
   case RADEON_ALLOCATED_VRAM_VIS:
      return ws->allocated_vram_vis;
   case RADEON_ALLOCATED_GTT:
      return ws->allocated_gtt;
   case RADEON_TIMESTAMP:
      query_drm(ws->fd, RADEON_INFO_TIMESTAMP, &v);
      return v;
   case RADEON_NUM_BYTES_MOVED:
      query_drm(ws->fd, RADEON_INFO_NUM_BYTES_MOVED, &v);
      return v;
   case RADEON_VRAM_USAGE:
   case RADEON_VRAM_VIS_USAGE:
      query_drm(ws->fd, RADEON_INFO_VRAM_USAGE, &v);
      return v;
   case RADEON_GTT_USAGE:
      query_drm(ws->fd, RADEON_INFO_GTT_USAGE, &v);
      return v;
   case RADEON_GPU_TEMPERATURE:
      query_drm(ws->fd, RADEON_INFO_CURRENT_GPU_TEMP, &v);
      return v;
   case RADEON_CURRENT_SCLK:
      query_drm(ws->fd, RADEON_INFO_CURRENT_GPU_SCLK, &v);
      return v;
   case RADEON_CURRENT_MCLK:
      query_drm(ws->fd, RADEON_INFO_CURRENT_GPU_MCLK, &v);
      return v;
   default:
      return 0;
   }
}

static bool
radv_radeon_read_registers(struct radeon_winsys *ws, unsigned reg_offset, unsigned num_registers, uint32_t *out)
{
   return false;
}

static bool
radv_radeon_query_gpuvm_fault(struct radeon_winsys *ws, struct radv_winsys_gpuvm_fault_info *fault_info)
{
   return false;
}

static void
radv_radeon_dump_nothing(struct radeon_winsys *ws, FILE *file)
{
}

static int
radv_radeon_get_fd(struct radeon_winsys *ws)
{
   return to_ws(ws)->fd;
}

static struct util_sync_provider *
radv_radeon_get_sync_provider(struct radeon_winsys *ws)
{
   return NULL; /* no syncobjs */
}

static int
radv_radeon_reserve_vmid(struct radeon_winsys *ws)
{
   return -ENOSYS;
}

static void
radv_radeon_unreserve_vmid(struct radeon_winsys *ws)
{
}

static void
radv_radeon_winsys_destroy(struct radeon_winsys *_ws)
{
   struct radv_radeon_drm_winsys *ws = to_ws(_ws);

   list_for_each_entry_safe (struct radv_radeon_fence, fence, &ws->fence_pool, link) {
      va_op(ws, fence->handle, fence->va, RADEON_VA_UNMAP);
      va_free(ws, fence->va, 4096);
      gem_close(ws->fd, fence->handle);
      FREE(fence);
   }

   util_vma_heap_finish(&ws->va32);
   util_vma_heap_finish(&ws->va64);
   simple_mtx_destroy(&ws->va_lock);
   simple_mtx_destroy(&ws->submit_lock);
   simple_mtx_destroy(&ws->fence_pool_lock);
   free(ws->relocs);
   free(ws->reloc_bos);
   free(ws->ib);
   close(ws->fd);
   FREE(ws);
}

VkResult
radv_radeon_drm_winsys_create(int fd, const struct radeon_info *info, const BITSET_WORD *debug_flags,
                              struct radeon_winsys **winsys)
{
   uint32_t va_start = 0;

   if (!query_drm(fd, RADEON_INFO_VA_START, &va_start))
      return VK_ERROR_INITIALIZATION_FAILED;

   struct radv_radeon_drm_winsys *ws = CALLOC_STRUCT(radv_radeon_drm_winsys);
   if (!ws)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   ws->info = *info;
   ws->dump_ibs = BITSET_TEST(debug_flags, RADV_DEBUG_DUMP_IBS);
   ws->num_relocs = 1;
   ws->max_relocs = 256;
   ws->relocs = malloc(ws->max_relocs * sizeof(*ws->relocs));
   ws->reloc_bos = calloc(ws->max_relocs, sizeof(*ws->reloc_bos));
   ws->ib = malloc((MAX_IB_DW + IB_PAD_DW) * 4);

   /* The address space belongs to the open file, which RADV opens once per VkDevice. */
   ws->fd = os_dupfd_cloexec(fd);

   if (!ws->relocs || !ws->reloc_bos || !ws->ib || ws->fd < 0) {
      if (ws->fd >= 0)
         close(ws->fd);
      free(ws->relocs);
      free(ws->reloc_bos);
      free(ws->ib);
      FREE(ws);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   va_start = MAX2(va_start, 1u << 20);
   util_vma_heap_init(&ws->va32, va_start, VA_32BIT_END - va_start);
   util_vma_heap_init(&ws->va64, VA_32BIT_END, VA_64BIT_END - VA_32BIT_END);
   simple_mtx_init(&ws->va_lock, mtx_plain);
   simple_mtx_init(&ws->submit_lock, mtx_plain);
   simple_mtx_init(&ws->fence_pool_lock, mtx_plain);
   list_inithead(&ws->fence_pool);

   ws->base = (struct radeon_winsys){
      .destroy = radv_radeon_winsys_destroy,
      .query_value = radv_radeon_query_value,
      .read_registers = radv_radeon_read_registers,
      .query_gpuvm_fault = radv_radeon_query_gpuvm_fault,
      .buffer_create = radv_radeon_bo_create,
      .buffer_destroy = radv_radeon_bo_destroy,
      .buffer_map = radv_radeon_bo_map,
      .buffer_from_ptr = radv_radeon_bo_from_ptr,
      .buffer_from_fd = radv_radeon_bo_from_fd,
      .buffer_get_fd = radv_radeon_bo_get_fd,
      .buffer_get_flags_from_fd = radv_radeon_bo_get_flags_from_fd,
      .buffer_unmap = radv_radeon_bo_unmap,
      .buffer_set_metadata = radv_radeon_bo_set_metadata,
      .buffer_get_metadata = radv_radeon_bo_get_metadata,
      .buffer_virtual_bind = radv_radeon_bo_virtual_bind,
      .buffer_make_resident = radv_radeon_bo_make_resident,
      .ctx_create = radv_radeon_ctx_create,
      .ctx_destroy = radv_radeon_ctx_destroy,
      .ctx_wait_idle = radv_radeon_ctx_wait_idle,
      .ctx_set_pstate = radv_radeon_ctx_set_pstate,
      .cs_domain = radv_radeon_cs_domain,
      .cs_create = radv_radeon_cs_create,
      .cs_destroy = radv_radeon_cs_destroy,
      .cs_reset = radv_radeon_cs_reset,
      .cs_chain = radv_radeon_cs_chain,
      .cs_unchain = radv_radeon_cs_unchain,
      .cs_finalize = radv_radeon_cs_finalize,
      .cs_grow = radv_radeon_cs_grow,
      .cs_set_last_cp_dma_header = radv_radeon_cs_set_last_cp_dma_header,
      .cs_get_last_cp_dma_header = radv_radeon_cs_get_last_cp_dma_header,
      .cs_submit = radv_radeon_cs_submit,
      .cs_add_buffer = radv_radeon_cs_add_buffer,
      .cs_execute_secondary = radv_radeon_cs_execute_secondary,
      .cs_execute_ib = radv_radeon_cs_execute_ib,
      .cs_chain_dgc_ib = radv_radeon_cs_chain_dgc_ib,
      .cs_dump = radv_radeon_cs_dump,
      .cs_annotate = radv_radeon_cs_annotate,
      .cs_pad = radv_radeon_cs_pad,
      .dump_bo_ranges = radv_radeon_dump_nothing,
      .dump_bo_log = radv_radeon_dump_nothing,
      .bo_wait_for_idle = radv_radeon_bo_wait_for_idle,
      .get_fd = radv_radeon_get_fd,
      .get_sync_provider = radv_radeon_get_sync_provider,
      .copy_sync_payloads = radv_radeon_copy_sync_payloads,
      .reserve_vmid = radv_radeon_reserve_vmid,
      .unreserve_vmid = radv_radeon_unreserve_vmid,
   };

   *winsys = &ws->base;
   return VK_SUCCESS;
}

/* Describe the chip the way amdgpu does, so that the shared code can derive the rest. */
VkResult
radv_radeon_drm_query_info(int fd, const BITSET_WORD *debug_flags, struct radeon_winsys_info *out)
{
   struct radeon_info *info = &out->base;
   struct drm_amdgpu_info_device dev = {0};
   struct drm_amdgpu_memory_info mem = {0};
   struct amdgpu_gpu_info gpu = {0};
   struct drm_radeon_gem_info gem = {0};
   uint32_t accel = 0, pci_id = 0, unmap_works = 0, ib_max = 0, v = 0;

   call_once(&sync_once, sync_init_once);
   memset(out, 0, sizeof(*out));

   if (!query_drm(fd, RADEON_INFO_ACCEL_WORKING2, &accel) || !accel ||
       !query_drm(fd, RADEON_INFO_DEVICE_ID, &pci_id) ||
       !query_drm(fd, RADEON_INFO_VA_UNMAP_WORKING, &unmap_works) || !unmap_works ||
       !query_drm(fd, RADEON_INFO_IB_VM_MAX_SIZE, &ib_max) || ib_max < MAX_IB_DW ||
       drmCommandWriteRead(fd, DRM_RADEON_GEM_INFO, &gem, sizeof(gem)))
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   enum radeon_family family = CHIP_UNKNOWN;
   switch (pci_id) {
#define CHIPSET(id, cfamily)                                                                                           \
   case id:                                                                                                            \
      family = CHIP_##cfamily;                                                                                         \
      break;
#include "pci_ids/radeonsi_pci_ids.h"
#undef CHIPSET
   default:
      break;
   }

   /* What the kernel programs into GB_ADDR_CONFIG, and the values amdgpu reports. */
   switch (family) {
   case CHIP_TAHITI:
      dev.external_rev = 0x05;
      dev.num_tcc_blocks = 12;
      dev.vram_bit_width = 384;
      gpu.gb_addr_cfg = 0x12011003;
      break;
   case CHIP_PITCAIRN:
      dev.external_rev = 0x15;
      dev.num_tcc_blocks = 8;
      dev.vram_bit_width = 256;
      gpu.gb_addr_cfg = 0x12011003;
      break;
   case CHIP_VERDE:
      dev.external_rev = 0x29;
      dev.num_tcc_blocks = 4;
      dev.vram_bit_width = 128;
      gpu.gb_addr_cfg = 0x12010002;
      break;
   case CHIP_OLAND:
      dev.external_rev = 0x3c;
      dev.num_tcc_blocks = 4;
      dev.vram_bit_width = 128;
      gpu.gb_addr_cfg = 0x12010002;
      break;
   case CHIP_HAINAN:
      dev.external_rev = 0x46;
      dev.num_tcc_blocks = 2;
      dev.vram_bit_width = 64;
      gpu.gb_addr_cfg = 0x02010001;
      break;
   default:
      /* GFX7 also runs on this kernel driver, but nobody tested it. */
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }

   info->drm_major = 2;
   info->drm_minor = 50;
   info->is_amdgpu = false;

   drmDevicePtr drm_device;
   if (drmGetDevice2(fd, 0, &drm_device))
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   if (drm_device->bustype == DRM_BUS_PCI) {
      info->pci.valid = true;
      info->pci.domain = drm_device->businfo.pci->domain;
      info->pci.bus = drm_device->businfo.pci->bus;
      info->pci.dev = drm_device->businfo.pci->dev;
      info->pci.func = drm_device->businfo.pci->func;
      dev.pci_rev = drm_device->deviceinfo.pci->revision_id;
   }
   drmFreeDevice(&drm_device);

   dev.device_id = pci_id;
   dev.family = FAMILY_SI;
   dev.vram_type = AMDGPU_VRAM_TYPE_GDDR5;
   dev.virtual_address_max = VA_64BIT_END;
   dev.virtual_address_alignment = 4096;
   dev.pte_fragment_size = 64 * 1024;
   dev.gart_page_size = 4096;
   dev.pcie_gen = 3;
   dev.pcie_num_lanes = 8;
   dev.sqc_inst_cache_size = 32;
   dev.sqc_data_cache_size = 16;

   uint32_t num_cu = 0, num_se = 0, num_sa = 0;
   if (!query_drm(fd, RADEON_INFO_ACTIVE_CU_COUNT, &num_cu) || !query_drm(fd, RADEON_INFO_MAX_SE, &num_se) ||
       !query_drm(fd, RADEON_INFO_MAX_SH_PER_SE, &num_sa) || !num_cu || !num_se || !num_sa)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   dev.num_shader_engines = num_se;
   dev.num_shader_arrays_per_engine = num_sa;
   dev.num_cu_per_sh = DIV_ROUND_UP(num_cu, num_se * num_sa);

   /* The kernel only tells how many CUs work, not which. Only the number is used. */
   for (unsigned i = 0; i < num_cu; i++) {
      const unsigned sa = i % (num_se * num_sa);
      dev.cu_bitmap[sa / num_sa][sa % num_sa] |= BITFIELD_BIT(i / (num_se * num_sa));
   }

   query_drm(fd, RADEON_INFO_NUM_BACKENDS, &dev.num_rb_pipes);
   dev.enabled_rb_pipes_mask = BITFIELD_MASK(dev.num_rb_pipes);
   if (query_drm(fd, RADEON_INFO_SI_BACKEND_ENABLED_MASK, &v))
      dev.enabled_rb_pipes_mask = v;

   if (query_drm(fd, RADEON_INFO_CLOCK_CRYSTAL_FREQ, &v))
      dev.gpu_counter_freq = v;
   if (query_drm(fd, RADEON_INFO_MAX_SCLK, &v))
      dev.max_engine_clock = v;
   dev.max_memory_clock = 1000 * 1000; /* unknown */

   mem.vram.total_heap_size = gem.vram_size;
   mem.cpu_accessible_vram.total_heap_size = gem.vram_visible;
   mem.gtt.total_heap_size = gem.gart_size;

   if (!query_drm(fd, RADEON_INFO_SI_TILE_MODE_ARRAY, gpu.gb_tile_mode) || !query_drm(fd, RADEON_INFO_TILING_CONFIG, &v))
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   /* The row size depends on the memory chips. */
   gpu.gb_addr_cfg &= C_0098F8_ROW_SIZE;
   gpu.gb_addr_cfg |= S_0098F8_ROW_SIZE((v >> 12) & 0x3);
   gpu.mc_arb_ramcfg = (v >> 4) & 0x3; /* the number of banks */

   /* Only the graphics ring. It also does compute, and copies use shaders or CP DMA. */
   const struct drm_amdgpu_info_hw_ip gfx_ip = {
      .hw_ip_version_major = 6,
      .available_rings = 1,
      .ib_start_alignment = 256,
      .ib_size_alignment = 32,
   };
   ac_fill_hw_ip_info(info, &dev, AMD_IP_GFX, &gfx_ip);
   info->ip[AMD_IP_GFX].num_instances = 1;
   info->max_submitted_ibs[AMD_IP_GFX] = 1;

   if (!ac_identify_chip(info, &dev) || info->family != family)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   snprintf(info->marketing_name, sizeof(info->marketing_name), "AMD Radeon 0x%04x on the radeon kernel driver", pci_id);

   ac_fill_memory_info(info, &dev, &mem);
   info->max_heap_size_kb = MIN2(info->max_heap_size_kb, 2 * 1024 * 1024);
   info->has_timeline_syncobj = false;
   info->has_vm_always_valid = true;

   ac_fill_hw_info(info, &dev);
   ac_fill_tiling_info(info, &gpu);
   ac_fill_feature_info(info, &dev);
   info->has_syncobj = false;
   info->has_fence_to_handle = false;
   info->has_sparse = false;

   struct drm_radeon_gem_userptr userptr = {0};
   info->has_userptr = drmCommandWriteRead(fd, DRM_RADEON_GEM_USERPTR, &userptr, sizeof(userptr)) == -EACCES;

   ac_fill_bug_info(info);
   ac_fill_tess_info(info);
   ac_fill_compiler_info(info, &dev, !BITSET_TEST(debug_flags, RADV_DEBUG_NO_CACHE_COMPAT));

   /* Without this mask no compute unit accepts work and the first dispatch hangs the GPU. */
   info->spi_cu_en = ~0;
   ac_get_raster_config(info, &info->pa_sc_raster_config, &info->pa_sc_raster_config_1, &info->se_tile_repeat);

   info->scratch_wavesize_granularity_shift = 10;
   info->scratch_wavesize_granularity = BITFIELD_BIT(10);
   info->max_scratch_waves = MAX2(32 * info->max_good_cu_per_sa * info->max_sa_per_se * info->num_se, 32);
   info->max_gflops = 128 * info->num_cu * info->max_gpu_freq_mhz / 1000;
   info->memory_bandwidth_gbps = DIV_ROUND_UP(info->memory_freq_mhz_effective * info->memory_bus_width / 8, 1000);
   info->pcie_gen = dev.pcie_gen;
   info->pcie_num_lanes = dev.pcie_num_lanes;
   info->pcie_bandwidth_mbps = info->pcie_num_lanes * 0.985 * 1024;

   out->syncobj_sync_type = radv_radeon_sync_type;
   out->global_priority_mask = BITFIELD_BIT(RADEON_CTX_PRIORITY_MEDIUM);
   return VK_SUCCESS;
}

int
radv_radeon_drm_query_heap_info(int fd, struct radeon_winsys_heap_info *heap_info)
{
   memset(heap_info, 0, sizeof(*heap_info));

   if (!query_drm(fd, RADEON_INFO_VRAM_USAGE, &heap_info->vram_usage) ||
       !query_drm(fd, RADEON_INFO_GTT_USAGE, &heap_info->gtt_usage))
      return -1;
   return 0;
}
