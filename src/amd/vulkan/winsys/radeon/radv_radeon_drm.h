/*
 * RADV on the "radeon" kernel driver (GFX6 chips that amdgpu doesn't drive).
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef RADV_RADEON_DRM_H
#define RADV_RADEON_DRM_H

#include "winsys/amdgpu/radv_amdgpu_winsys_public.h"

VkResult radv_radeon_drm_winsys_create(int fd, const struct radeon_info *info, const BITSET_WORD *debug_flags,
                                       struct radeon_winsys **winsys);

VkResult radv_radeon_drm_query_info(int fd, const BITSET_WORD *debug_flags, struct radeon_winsys_info *info);

int radv_radeon_drm_query_heap_info(int fd, struct radeon_winsys_heap_info *heap_info);

#endif /* RADV_RADEON_DRM_H */
