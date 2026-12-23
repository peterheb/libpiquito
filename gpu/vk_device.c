/* Vulkan lazy loader, multi-GPU enumerator, ~5 ms CPU-vs-GPU startup probe,
 * and shared buffer / pipeline helpers.
 *
 * Zero build-time Vulkan SDK dependencies (uses gpu/vk_min.h) and zero runtime
 * hard dependencies (loads libvulkan.so.1 via dlopen, or System32's
 * vulkan-1.dll via LoadLibraryExW, and quietly falls back to CPU if absent, broken, or slower than
 * CPU by less than 1.35x).
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "vk_internal.h"
#include "env.h"
#include "kernels.h"
#include "os.h"
#include "pool.h"
#include "shaders_spv.h"
#include "vmath.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifndef PK_NO_THREADS
#include <pthread.h>
static pthread_mutex_t g_vk_mu = PTHREAD_MUTEX_INITIALIZER;
static void vk_lock(void) { pthread_mutex_lock(&g_vk_mu); }
static void vk_unlock(void) { pthread_mutex_unlock(&g_vk_mu); }
#else
static void vk_lock(void) {}
static void vk_unlock(void) {}
#endif

#define PK_VK_MIN_VRAM            (256ull * 1024ull * 1024ull)

/* FP32 <-> IEEE-754 binary16 helpers (round-to-nearest-even) */
uint16_t pk_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round = (mant >> (shift - 1)) & 1u;
        return (uint16_t)(sign | ((mant >> shift) + round));
    }
    if (exp >= 31)
        return (uint16_t)(sign | 0x7c00u);
    uint32_t r = mant + 0x00000fffu + ((mant >> 13) & 1u);
    if (r & 0x00800000u) {
        r = 0;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
}

float pk_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03ffu;
            u = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void *dl_open_vulkan(void) {
#ifdef _WIN32
    /* System32 alone, where every GPU driver and the Vulkan runtime install
     * the loader. The default search reaches the current folder and PATH on
     * a PC with no Vulkan driver, so a vulkan-1.dll left in a folder of
     * downloads would run in the program that transcribes them. */
    return (void *)LoadLibraryExW(L"vulkan-1.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
    void *h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h)
        h = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    return h;
#endif
}

static void *dl_sym(void *lib, const char *name) {
#ifdef _WIN32
    FARPROC p = GetProcAddress((HMODULE)lib, name);
    void *r;
    memcpy(&r, &p, sizeof r);
    return r;
#else
    return dlsym(lib, name);
#endif
}

static void dl_close(void *lib) {
    if (!lib) return;
#ifdef _WIN32
    FreeLibrary((HMODULE)lib);
#else
    dlclose(lib);
#endif
}

#define LOAD_INST(c, fn) do { \
    PFN_vkVoidFunction _p = (c)->vkGetInstanceProcAddr((c)->inst, #fn); \
    memcpy(&(c)->fn, &_p, sizeof _p); \
} while (0)

#define LOAD_DEV(c, fn) do { \
    PFN_vkVoidFunction _p = (c)->vkGetDeviceProcAddr((c)->dev, #fn); \
    memcpy(&(c)->fn, &_p, sizeof _p); \
} while (0)

static int load_instance_procs(pk_vk_ctx *c) {
    LOAD_INST(c, vkDestroyInstance);
    LOAD_INST(c, vkEnumeratePhysicalDevices);
    LOAD_INST(c, vkGetPhysicalDeviceProperties);
    LOAD_INST(c, vkGetPhysicalDeviceProperties2);
    LOAD_INST(c, vkGetPhysicalDeviceFeatures2);
    LOAD_INST(c, vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(c, vkGetPhysicalDeviceMemoryProperties);
    LOAD_INST(c, vkGetPhysicalDeviceMemoryProperties2);
    LOAD_INST(c, vkEnumerateDeviceExtensionProperties);
    LOAD_INST(c, vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);
    LOAD_INST(c, vkCreateDevice);
    LOAD_INST(c, vkDestroyDevice);
    LOAD_INST(c, vkGetDeviceProcAddr);
    return c->vkEnumeratePhysicalDevices && c->vkGetPhysicalDeviceProperties
        && c->vkGetPhysicalDeviceProperties2 && c->vkGetPhysicalDeviceFeatures2
        && c->vkGetPhysicalDeviceQueueFamilyProperties && c->vkGetPhysicalDeviceMemoryProperties
        && c->vkCreateDevice && c->vkDestroyDevice && c->vkGetDeviceProcAddr ? 0 : -1;
}

static int load_device_procs(pk_vk_ctx *c) {
    LOAD_DEV(c, vkGetDeviceQueue);
    LOAD_DEV(c, vkQueueSubmit);
    LOAD_DEV(c, vkQueueWaitIdle);
    LOAD_DEV(c, vkDeviceWaitIdle);
    LOAD_DEV(c, vkCreateFence);
    LOAD_DEV(c, vkDestroyFence);
    LOAD_DEV(c, vkResetFences);
    LOAD_DEV(c, vkWaitForFences);
    LOAD_DEV(c, vkCreateBuffer);
    LOAD_DEV(c, vkDestroyBuffer);
    LOAD_DEV(c, vkGetBufferMemoryRequirements);
    LOAD_DEV(c, vkAllocateMemory);
    LOAD_DEV(c, vkFreeMemory);
    LOAD_DEV(c, vkBindBufferMemory);
    LOAD_DEV(c, vkMapMemory);
    LOAD_DEV(c, vkUnmapMemory);
    LOAD_DEV(c, vkFlushMappedMemoryRanges);
    LOAD_DEV(c, vkInvalidateMappedMemoryRanges);
    LOAD_DEV(c, vkCreateShaderModule);
    LOAD_DEV(c, vkDestroyShaderModule);
    LOAD_DEV(c, vkCreateDescriptorSetLayout);
    LOAD_DEV(c, vkDestroyDescriptorSetLayout);
    LOAD_DEV(c, vkCreatePipelineLayout);
    LOAD_DEV(c, vkDestroyPipelineLayout);
    LOAD_DEV(c, vkCreateComputePipelines);
    LOAD_DEV(c, vkDestroyPipeline);
    LOAD_DEV(c, vkCreateDescriptorPool);
    LOAD_DEV(c, vkDestroyDescriptorPool);
    LOAD_DEV(c, vkResetDescriptorPool);
    LOAD_DEV(c, vkAllocateDescriptorSets);
    LOAD_DEV(c, vkUpdateDescriptorSets);
    LOAD_DEV(c, vkCreateCommandPool);
    LOAD_DEV(c, vkDestroyCommandPool);
    LOAD_DEV(c, vkAllocateCommandBuffers);
    LOAD_DEV(c, vkFreeCommandBuffers);
    LOAD_DEV(c, vkResetCommandBuffer);
    LOAD_DEV(c, vkBeginCommandBuffer);
    LOAD_DEV(c, vkEndCommandBuffer);
    LOAD_DEV(c, vkCmdBindPipeline);
    LOAD_DEV(c, vkCmdBindDescriptorSets);
    LOAD_DEV(c, vkCmdPushConstants);
    LOAD_DEV(c, vkCmdDispatch);
    LOAD_DEV(c, vkCmdCopyBuffer);
    LOAD_DEV(c, vkCmdPipelineBarrier);
    return c->vkGetDeviceQueue && c->vkQueueSubmit && c->vkCreateBuffer
        && c->vkAllocateMemory && c->vkCreateComputePipelines && c->vkCmdDispatch ? 0 : -1;
}

/* ----------------------------------------------------- buffer & pipeline --- */

static uint32_t find_mem_type_heap(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
                                   VkFlags req, VkFlags forbid, uint64_t min_heap) {
    uint32_t best = UINT32_MAX;
    uint64_t best_sz = 0;
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if (!(bits & (1u << i))) continue;
        VkFlags fl = mp->memoryTypes[i].propertyFlags;
        if ((fl & req) != req || (fl & forbid) != 0) continue;
        uint64_t sz = mp->memoryHeaps[mp->memoryTypes[i].heapIndex].size;
        if (sz < min_heap) continue;
        if (best == UINT32_MAX || sz > best_sz) {
            best = i;
            best_sz = sz;
        }
    }
    return best;
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
                              VkFlags req, VkFlags forbid) {
    return find_mem_type_heap(mp, bits, req, forbid, 0);
}

int pk_vk_buf_alloc(pk_vk_ctx *c, pk_vk_buf *b, VkDeviceSize size, VkFlags usage, int host_visible) {
    memset(b, 0, sizeof *b);
    if (c->lost) return -1;
    if (size == 0) size = 16;
    b->size = size;

    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size  = size;
    bci.usage = usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (c->vkCreateBuffer(c->dev, &bci, NULL, &b->buf) != VK_SUCCESS)
        return -1;

    VkMemoryRequirements mr = {0};
    c->vkGetBufferMemoryRequirements(c->dev, b->buf, &mr);

    uint32_t mtype;
    VkFlags  mflags;
    if (host_visible) {
        mtype  = c->host_mem_type;
        mflags = c->host_mem_flags;
        if (!(mr.memoryTypeBits & (1u << mtype))) {
            VkPhysicalDeviceMemoryProperties mp;
            c->vkGetPhysicalDeviceMemoryProperties(c->phys, &mp);
            mtype = find_mem_type(&mp, mr.memoryTypeBits,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                  | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
            if (mtype == UINT32_MAX)
                mtype = find_mem_type(&mp, mr.memoryTypeBits,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
            if (mtype == UINT32_MAX) {
                c->vkDestroyBuffer(c->dev, b->buf, NULL);
                b->buf = 0;
                return -1;
            }
            mflags = mp.memoryTypes[mtype].propertyFlags;
        }
        b->device_only = 0;
    } else {
        mtype  = c->dev_mem_type;
        mflags = c->dev_mem_flags;
        if (!(mr.memoryTypeBits & (1u << mtype))) {
            VkPhysicalDeviceMemoryProperties mp;
            c->vkGetPhysicalDeviceMemoryProperties(c->phys, &mp);
            mtype = find_mem_type(&mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
            if (mtype == UINT32_MAX) {
                c->vkDestroyBuffer(c->dev, b->buf, NULL);
                b->buf = 0;
                return -1;
            }
            mflags = mp.memoryTypes[mtype].propertyFlags;
        }
        b->device_only = !(mflags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }

    VkMemoryAllocateInfo mai = {0};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mtype;
    if (c->vkAllocateMemory(c->dev, &mai, NULL, &b->mem) != VK_SUCCESS) {
        c->vkDestroyBuffer(c->dev, b->buf, NULL);
        b->buf = 0;
        return -1;
    }
    if (c->vkBindBufferMemory(c->dev, b->buf, b->mem, 0) != VK_SUCCESS) {
        pk_vk_buf_free(c, b);
        return -1;
    }
    b->coherent = (mflags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    b->host_cached = (mflags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
    if (!b->device_only) {
        if (c->vkMapMemory(c->dev, b->mem, 0, VK_WHOLE_SIZE, 0, &b->mapped) != VK_SUCCESS) {
            pk_vk_buf_free(c, b);
            return -1;
        }
    }
    return 0;
}

void pk_vk_buf_free(pk_vk_ctx *c, pk_vk_buf *b) {
    if (!b) return;
    if (c->lost) {                  /* a lost device's objects are left alone */
        memset(b, 0, sizeof *b);
        return;
    }
    if (b->mapped && b->mem) c->vkUnmapMemory(c->dev, b->mem);
    if (b->buf) c->vkDestroyBuffer(c->dev, b->buf, NULL);
    if (b->mem) c->vkFreeMemory(c->dev, b->mem, NULL);
    memset(b, 0, sizeof *b);
}

static int vk_copy_sync(pk_vk_ctx *c, VkBuffer src, VkDeviceSize src_off,
                        VkBuffer dst, VkDeviceSize dst_off, VkDeviceSize size, int to_host) {
    pk_lock_take(c->q_lock);
    if (c->lost) {                  /* the last copy may still be pending */
        pk_lock_give(c->q_lock);
        return -1;
    }
    c->vkResetCommandBuffer(c->xfer_cmd, 0);
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    c->vkBeginCommandBuffer(c->xfer_cmd, &bi);
    VkBufferCopy reg = { src_off, dst_off, size };
    c->vkCmdCopyBuffer(c->xfer_cmd, src, dst, 1, &reg);
    if (to_host)
        pk_vk_barrier_xfer_to_host(c, c->xfer_cmd);
    c->vkEndCommandBuffer(c->xfer_cmd);
    VkResult vr = pk_vk_submit_locked(c, c->xfer_cmd, c->xfer_fen);
    pk_lock_give(c->q_lock);
    return vr == VK_SUCCESS ? 0 : -1;
}

/* Model weights have already been unpacked into a staging buffer.
 * Take the same lock and check for a timed-out transfer before reusing
 * the shared command buffer, as for any other upload. */
int pk_vk_copy_weights(pk_vk_ctx *c, VkBuffer src, VkBuffer dst, VkDeviceSize size) {
    return vk_copy_sync(c, src, 0, dst, 0, size, 0);
}

int pk_vk_buf_upload(pk_vk_ctx *c, pk_vk_buf *dst, const void *src, VkDeviceSize size, VkDeviceSize dst_off) {
    if (c->lost) return -1;
    if (size == 0) return 0;
    if (dst->mapped) {
        memcpy((unsigned char *)dst->mapped + dst_off, src, (size_t)size);
        if (!dst->coherent && c->vkFlushMappedMemoryRanges) {
            VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, dst->mem, 0, VK_WHOLE_SIZE };
            c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
        }
        return 0;
    }
    pk_vk_buf stg;
    if (pk_vk_buf_alloc(c, &stg, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1) != 0)
        return -1;
    memcpy(stg.mapped, src, (size_t)size);
    if (!stg.coherent && c->vkFlushMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, stg.mem, 0, VK_WHOLE_SIZE };
        c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
    }
    int rc = vk_copy_sync(c, stg.buf, 0, dst->buf, dst_off, size, 0);
    pk_vk_buf_free(c, &stg);
    return rc;
}

int pk_vk_buf_download(pk_vk_ctx *c, void *dst, pk_vk_buf *src, VkDeviceSize size, VkDeviceSize src_off) {
    if (c->lost) return -1;
    if (size == 0) return 0;
    if (pk_vk_buf_readable(c, src)) {
        if (!src->coherent && c->vkInvalidateMappedMemoryRanges) {
            VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, src->mem, 0, VK_WHOLE_SIZE };
            c->vkInvalidateMappedMemoryRanges(c->dev, 1, &r);
        }
        memcpy(dst, (const unsigned char *)src->mapped + src_off, (size_t)size);
        return 0;
    }
    pk_vk_buf stg;
    if (pk_vk_buf_alloc(c, &stg, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1) != 0)
        return -1;
    int rc = vk_copy_sync(c, src->buf, src_off, stg.buf, 0, size, 1);
    if (rc == 0) {
        if (!stg.coherent && c->vkInvalidateMappedMemoryRanges) {
            VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, stg.mem, 0, VK_WHOLE_SIZE };
            c->vkInvalidateMappedMemoryRanges(c->dev, 1, &r);
        }
        memcpy(dst, stg.mapped, (size_t)size);
    }
    pk_vk_buf_free(c, &stg);
    return rc;
}

/* Intel Gen12 Iris Xe drivers prefer different register tiles: 1 x 10 on
 * Windows and 2 x 8 on Linux Mesa ANV (2 x 8 regresses on Windows;
 * gpu/CLIMB.md, 2026-12-11). Apply by OS across unified Iris Xe parts
 * (Tiger/Alder/Raptor Lake) so other Iris Xe PCI IDs do not fall back to the
 * slower 64 x 64 tile. */
static pk_vk_tile xe_tile(const pk_vk_ctx *c) {
    if (c->is_iris_xe) {
#ifdef _WIN32
        return (pk_vk_tile){ 1, 10 };
#elif defined(__linux__)
        return (pk_vk_tile){ 2, 8 };
#endif
    }
    return (pk_vk_tile){ 0, 0 };
}

static int pipe_create_spec(pk_vk_ctx *c, pk_vk_pipe *p, const uint32_t *spv, size_t spv_bytes,
                            uint32_t n_bindings, uint32_t pc_size, uint32_t req_subg,
                            const VkSpecializationInfo *ext_spec) {
    memset(p, 0, sizeof *p);
    p->n_bindings = n_bindings;
    p->pc_size = pc_size;

    /* The probe and the encoder both build Tier 2 here. The shader's
     * loop bounds and its dispatch grid come from the same tile. */
    const VkSpecializationMapEntry entries[] = {
        { 0, offsetof(pk_vk_tile, rows),   sizeof(uint32_t) },
        { 1, offsetof(pk_vk_tile, frames), sizeof(uint32_t) }
    };
    const VkSpecializationInfo spec = { 2, entries, sizeof p->xe, &p->xe };
    if (spv == pk_spv_gemm_q8_t2) {
        p->xe = xe_tile(c);
        if (p->xe.rows) {
            spv = pk_spv_gemm_q8_t2_xe;
            spv_bytes = sizeof pk_spv_gemm_q8_t2_xe;
        }
    }

    VkShaderModuleCreateInfo smci = {0};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_bytes;
    smci.pCode = spv;
    VkShaderModule sm = 0;
    if (c->vkCreateShaderModule(c->dev, &smci, NULL, &sm) != VK_SUCCESS)
        return -1;

    VkDescriptorSetLayoutBinding binds[16];
    if (n_bindings > 16) { c->vkDestroyShaderModule(c->dev, sm, NULL); return -1; }
    for (uint32_t i = 0; i < n_bindings; i++) {
        memset(&binds[i], 0, sizeof binds[i]);
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = {0};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = n_bindings;
    dslci.pBindings = binds;
    if (c->vkCreateDescriptorSetLayout(c->dev, &dslci, NULL, &p->dsl) != VK_SUCCESS) {
        c->vkDestroyShaderModule(c->dev, sm, NULL);
        return -1;
    }

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size };
    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &p->dsl;
    plci.pushConstantRangeCount = pc_size ? 1u : 0u;
    plci.pPushConstantRanges = pc_size ? &pcr : NULL;
    if (c->vkCreatePipelineLayout(c->dev, &plci, NULL, &p->pl) != VK_SUCCESS) {
        c->vkDestroyDescriptorSetLayout(c->dev, p->dsl, NULL);
        c->vkDestroyShaderModule(c->dev, sm, NULL);
        memset(p, 0, sizeof *p);
        return -1;
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {0};
    rss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    rss.requiredSubgroupSize = req_subg;

    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    if (ext_spec)
        cpci.stage.pSpecializationInfo = ext_spec;
    else if (p->xe.rows)
        cpci.stage.pSpecializationInfo = &spec;
    int subg_ok = (req_subg == 16u) ? c->has_subg_ctrl_16 : c->has_subg_ctrl;
    if (req_subg && subg_ok) {
        cpci.stage.pNext = &rss;
        cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    cpci.layout = p->pl;

    VkResult vr = c->vkCreateComputePipelines(c->dev, 0, 1, &cpci, NULL, &p->pipe);
    c->vkDestroyShaderModule(c->dev, sm, NULL);
    if (vr != VK_SUCCESS) {
        pk_vk_pipe_free(c, p);
        return -1;
    }
    return 0;
}

int pk_vk_pipe_create(pk_vk_ctx *c, pk_vk_pipe *p, const uint32_t *spv, size_t spv_bytes,
                      uint32_t n_bindings, uint32_t pc_size, uint32_t req_subg) {
    return pipe_create_spec(c, p, spv, spv_bytes, n_bindings, pc_size, req_subg, NULL);
}

void pk_vk_pipe_free(pk_vk_ctx *c, pk_vk_pipe *p) {
    if (!p) return;
    if (c->lost) {                  /* a lost device's objects are left alone */
        memset(p, 0, sizeof *p);
        return;
    }
    if (p->pipe) c->vkDestroyPipeline(c->dev, p->pipe, NULL);
    if (p->pl)   c->vkDestroyPipelineLayout(c->dev, p->pl, NULL);
    if (p->dsl)  c->vkDestroyDescriptorSetLayout(c->dev, p->dsl, NULL);
    memset(p, 0, sizeof *p);
}

void pk_vk_write_ds(pk_vk_ctx *c, VkDescriptorSet ds, uint32_t n, const VkBuffer *bufs) {
    VkDescriptorBufferInfo dbi[16];
    VkWriteDescriptorSet   wds[16];
    if (n > 16) return;
    for (uint32_t i = 0; i < n; i++) {
        dbi[i] = (VkDescriptorBufferInfo){ bufs[i], 0, VK_WHOLE_SIZE };
        memset(&wds[i], 0, sizeof wds[i]);
        wds[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[i].dstSet = ds;
        wds[i].dstBinding = i;
        wds[i].descriptorCount = 1;
        wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds[i].pBufferInfo = &dbi[i];
    }
    c->vkUpdateDescriptorSets(c->dev, n, wds, 0, NULL);
}

/* A device that is lost. Windows resets a GPU it finds not answering (a
 * TDR), and the Vulkan device on it is gone. On an RTX Spark N1X (Windows
 * 11 on Arm, Vulkan 1.4.351) that happened to Cohere 2B five times in about
 * 120 passes over a three-hour book, each with nvlddmkm's event 153 and a
 * LiveKernelEvent 141 in Windows's logs, and with the validation layer
 * finding nothing in what this program asked of the device. The batch
 * failed, the encoder was freed so the CPU could finish, and
 * vkDestroyCommandPool never came back: the calling thread inside the
 * driver for as long as it was left (8,331 s once), the GPU idle
 * (gpu/CLIMB.md, 2026-12-12).
 *
 * So a device one submission failed on is not touched again. c->lost stops
 * every later submission and every destroy; the encoder's caller falls back
 * to the CPU as for any failed encode; the next model to open gets a new
 * device (reopen_locked); and what the lost one held is left to the
 * process's end. Vulkan allows destroying
 * a lost device's objects. That driver does not survive it, and the memory
 * is not worth finding out which others do. The pass that lost its GPU
 * with this in place ended in 82 s for the GPU's 50, its transcript whole.
 *
 * The wait is bounded for the same reason: a submission that never finishes
 * may not hold a transcript for ever. 120 s is far past the longest a
 * working device was seen to take over one (3.1 s, the N1X, same entry;
 * an encode is cut into submissions of PK_VK_PART_S, 0.1 s), and as many
 * times longer as the device measured slower than the CPU, for one forced
 * with --gpu. PIQUITO_GPU_STALL=n gives up on the process's nth wait at once, for
 * the check (tests/check-c.sh), which is the same path as a lost device. */
#define PK_VK_WAIT_S 120.0
static uint64_t wait_ns(const pk_vk_ctx *c) {
    static int n_waits;
    const int stall = pk_env_int("PIQUITO_GPU_STALL", 0);
    if (stall && ++n_waits == stall)
        return 0;
    double s = PK_VK_WAIT_S;
    if (c->info.gpu_gmac > 0.0 && c->info.cpu_gmac > c->info.gpu_gmac)
        s *= c->info.cpu_gmac / c->info.gpu_gmac;
    return (uint64_t)(s * 1e9);
}

/* cmd submitted and waited for, the queue's lock held by the caller.
 * Anything but VK_SUCCESS loses the device (above). */
VkResult pk_vk_submit_locked(pk_vk_ctx *c, VkCommandBuffer cmd, VkFence fen) {
    if (c->lost)
        return VK_ERROR_DEVICE_LOST;
    VkResult vr = c->vkResetFences(c->dev, 1, &fen);
    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    if (vr == VK_SUCCESS)
        vr = c->vkQueueSubmit(c->queue, 1, &si, fen);
    if (vr == VK_SUCCESS)
        vr = c->vkWaitForFences(c->dev, 1, &fen, VK_TRUE, wait_ns(c));
    if (vr != VK_SUCCESS)
        c->lost = 1;
    return vr;
}

int pk_vk_submit_sync(pk_vk_ctx *c, VkCommandBuffer cmd, VkFence fen) {
    pk_lock_take(c->q_lock);
    VkResult vr = pk_vk_submit_locked(c, cmd, fen);
    pk_lock_give(c->q_lock);
    return vr == VK_SUCCESS ? 0 : -1;
}

/* A submission that says it finished may not have. An Adreno X2-85's driver
 * (Vulkan 1.4.295, Windows 11 on Arm) stops a submission that has run 2.5 s
 * and reports it done: vkQueueSubmit, vkWaitForFences and vkDeviceWaitIdle
 * all VK_SUCCESS, its buffers as far as it got, and the device lost to the
 * submissions after it. 7 of 20 transcriptions of test.wav there held a
 * chunk of that (gpu/CLIMB.md, 2026-12-03). Vulkan allows the fence's
 * VK_SUCCESS for a lost device, so the results say nothing. What does: the
 * last command of the submission copies four bytes the host chose
 * (pk_vk_cmd_done), and pk_vk_submit_done reads them back. A submission cut
 * off never reaches the copy. */
static void flush_done(pk_vk_ctx *c, pk_vk_buf *b, int to_host) {
    if (b->coherent)
        return;
    VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, b->mem, 0, VK_WHOLE_SIZE };
    if (to_host && c->vkInvalidateMappedMemoryRanges)
        c->vkInvalidateMappedMemoryRanges(c->dev, 1, &r);
    else if (!to_host && c->vkFlushMappedMemoryRanges)
        c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
}

/* The copy that ends a submission pk_vk_submit_done is to run: recorded
 * after everything else, and before vkEndCommandBuffer. -1 where the two
 * buffers cannot be had. */
int pk_vk_cmd_done(pk_vk_ctx *c, VkCommandBuffer cmd) {
    pk_lock_take(c->q_lock);
    if (c->lost) {
        pk_lock_give(c->q_lock);
        return -1;
    }
    int ok = c->done_src.mapped && c->done_dst.mapped;
    if (!ok) {
        pk_vk_buf_free(c, &c->done_src);
        pk_vk_buf_free(c, &c->done_dst);
        ok = pk_vk_buf_alloc(c, &c->done_src, 16, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1) == 0
             && pk_vk_buf_alloc(c, &c->done_dst, 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1) == 0
             && c->done_src.mapped && c->done_dst.mapped;
    }
    pk_lock_give(c->q_lock);
    if (!ok)
        return -1;
    /* Vulkan orders two commands only where a barrier says so, and no
     * barrier recorded before this point makes a copy wait: the layers' are
     * compute to compute, a submission's last is compute or transfer to the
     * host. This one names no memory and says that alone: every dispatch and
     * copy recorded so far has finished before the copy below starts. No
     * driver measured runs the four bytes ahead of the dispatches, but
     * without this one may, and the proof would then prove nothing. */
    c->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 0, NULL);
    VkBufferCopy reg = { 0, 0, 4 };
    c->vkCmdCopyBuffer(cmd, c->done_src.buf, c->done_dst.buf, 1, &reg);
    pk_vk_barrier_xfer_to_host(c, cmd);
    return 0;
}

/* pk_vk_submit_sync for a submission that ends in pk_vk_cmd_done: 0 where
 * it ran to that end, -1 where Vulkan says it failed or the copy was never
 * made */
int pk_vk_submit_done(pk_vk_ctx *c, VkCommandBuffer cmd, VkFence fen) {
    pk_lock_take(c->q_lock);
    /* A different encoder may have timed out since this one recorded its
     * copy. The pending submission still owns both buffers in that case. */
    if (c->lost || !c->done_src.mapped || !c->done_dst.mapped) {
        pk_lock_give(c->q_lock);
        return -1;
    }
    uint32_t want = ++c->done_seq, got = 0;
    if (!want)
        want = ++c->done_seq;       /* 0 is what the host leaves in done_dst */
    memcpy(c->done_src.mapped, &want, sizeof want);
    memcpy(c->done_dst.mapped, &got, sizeof got);
    flush_done(c, &c->done_src, 0);
    flush_done(c, &c->done_dst, 0);
    if (pk_vk_submit_locked(c, cmd, fen) != VK_SUCCESS) {
        pk_lock_give(c->q_lock);
        return -1;                  /* no fence yet, so no host read */
    }
    flush_done(c, &c->done_dst, 1);
    memcpy(&got, c->done_dst.mapped, sizeof got);
    if (got != want)
        c->lost = 1;                /* cut off: the submissions after it would be too */
    pk_lock_give(c->q_lock);
    return got == want ? 0 : -1;
}

void pk_vk_cmd_gemm(pk_vk_ctx *c, VkCommandBuffer cmd, const pk_vk_pipe *gp,
                    VkDescriptorSet ds, const pk_vk_pc_gemm *pc) {
    if (gp == &c->pipes.gemm_t2 && c->use_t2_wmma == 1 && c->pipes.gemm_t2_wmma.pipe
        && pc->T >= 64u && pc->R >= 128u && (pc->w_off & 3u) == 0u) {
        const pk_vk_pipe *wp = &c->pipes.gemm_t2_wmma;
        c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, wp->pipe);
        c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, wp->pl, 0, 1, &ds, 0, NULL);
        c->vkCmdPushConstants(cmd, wp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof *pc, pc);
        c->vkCmdDispatch(cmd, (pc->R + 127u) / 128u, (pc->T + 127u) / 128u, 1u);
        return;
    }
    if (gp == &c->pipes.gemm_t2 && c->use_t2_wmma == 2 && c->pipes.gemm_t2_xmx.pipe
        && pc->T >= 64u && pc->R >= 128u && (pc->w_off & 3u) == 0u) {
        const pk_vk_pipe *wp = &c->pipes.gemm_t2_xmx;
        c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, wp->pipe);
        c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, wp->pl, 0, 1, &ds, 0, NULL);
        c->vkCmdPushConstants(cmd, wp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof *pc, pc);
        c->vkCmdDispatch(cmd, (pc->R + 127u) / 128u, (pc->T + 127u) / 128u, 1u);
        return;
    }
    const pk_vk_grid grid = pk_vk_gemm_grid(gp, pc->R, pc->T);
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gp->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gp->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, gp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof *pc, pc);
    c->vkCmdDispatch(cmd, grid.x, grid.y, 1u);
}

void pk_vk_barrier_compute(pk_vk_ctx *c, VkCommandBuffer cmd) {
    VkMemoryBarrier mb = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
    };
    c->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

void pk_vk_barrier_xfer_to_compute(pk_vk_ctx *c, VkCommandBuffer cmd) {
    VkMemoryBarrier mb = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
    };
    c->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

void pk_vk_barrier_compute_to_xfer(pk_vk_ctx *c, VkCommandBuffer cmd) {
    VkMemoryBarrier mb = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT
    };
    c->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

void pk_vk_barrier_compute_to_host(pk_vk_ctx *c, VkCommandBuffer cmd) {
    VkMemoryBarrier mb = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_SHADER_WRITE_BIT,
        VK_ACCESS_HOST_READ_BIT
    };
    c->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

void pk_vk_barrier_xfer_to_host(pk_vk_ctx *c, VkCommandBuffer cmd) {
    VkMemoryBarrier mb = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_HOST_READ_BIT
    };
    c->vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

static void free_pipes_locked(pk_vk_ctx *c) {
    pk_vk_pipe_free(c, &c->pipes.gemm_t1);
    pk_vk_pipe_free(c, &c->pipes.gemm_t2);
    pk_vk_pipe_free(c, &c->pipes.gemm_t2_wmma);
    pk_vk_pipe_free(c, &c->pipes.gemm_t2_xmx);
    pk_vk_pipe_free(c, &c->pipes.gemm_t3);
    pk_vk_pipe_free(c, &c->pipes.layernorm);
    pk_vk_pipe_free(c, &c->pipes.quant_cast);
    pk_vk_pipe_free(c, &c->pipes.conv3x3s2);
    pk_vk_pipe_free(c, &c->pipes.conv_glu_dw);
    pk_vk_pipe_free(c, &c->pipes.pos_emb);
    pk_vk_pipe_free(c, &c->pipes.rel_attn);
    pk_vk_pipe_free(c, &c->pipes.rel_attn_wmma);
    pk_vk_pipe_free(c, &c->pipes.rope_attn);
    pk_vk_pipe_free(c, &c->pipes.diar_ops);
    pk_vk_pipe_free(c, &c->pipes.cohere_swiglu);
    pk_vk_pipe_free(c, &c->pipes.cohere_qknorm_rope);
    pk_vk_pipe_free(c, &c->pipes.cohere_attn);
    pk_vk_pipe_free(c, &c->pipes.cohere_attn_wmma96);
    pk_vk_pipe_free(c, &c->pipes.cohere_attn_wmma160);
    pk_vk_pipe_free(c, &c->pipes.dec_q8_gemm);
    pk_vk_pipe_free(c, &c->pipes.dec_q8_qkv);
    pk_vk_pipe_free(c, &c->pipes.dec_q8_pair);
    pk_vk_pipe_free(c, &c->pipes.dec_embed);
    pk_vk_pipe_free(c, &c->pipes.dec_util);
    pk_vk_pipe_free(c, &c->pipes.dec_kv_store);
    pk_vk_pipe_free(c, &c->pipes.dec_attn_q8);
    pk_vk_pipe_free(c, &c->pipes.dec_attn_reduce);
    pk_vk_pipe_free(c, &c->pipes.qw_prefill_attn);
    pk_vk_pipe_free(c, &c->pipes.qw_prefill_attn_wmma);
    pk_vk_pipe_free(c, &c->pipes.qw_enc_ops);
    pk_vk_pipe_free(c, &c->pipes.qw_enc_attn);
    pk_vk_pipe_free(c, &c->pipes.qw_enc_attn_xmx);
    pk_vk_pipe_free(c, &c->pipes.gigaam_fe_conv);
    pk_vk_pipe_free(c, &c->pipes.gigaam_qkv_rope);
    pk_vk_pipe_free(c, &c->pipes.gigaam_attn);
    pk_vk_pipe_free(c, &c->pipes.gigaam_conv);
    pk_vk_pipe_free(c, &c->pipes.gigaam_post);
    c->pipes.rel_attn_bq = 0u;
    c->pipes.ready = 0;
}

static double probe_tier(pk_vk_ctx *c, int tier, int t2_wmma, int *exact_out, int sanity_only);

/* Whether this device's cooperative matrices give the right answers, asked
 * of it once, before the first attention shader that uses them: the same
 * check the GEMM tiers pass before they are picked, in INT8 where it has
 * them, whose sums have one right answer. A driver may offer matrices and
 * get them wrong. AMD's for Windows (32.0.21042.62) does on an RDNA 2 iGPU,
 * which has no matrix cores: the INT8 GEMM failed its check there and dot4x8
 * ran in its place, but the attention shaders, which had no check, ran on
 * and nano wrote one phrase over and over (gpu/CLIMB.md, 2026-12-23). */
static int matrices_right(pk_vk_ctx *c) {
    if (!c->mat_asked) {
        int ex = 0;
        c->mat_asked = 1;
        if (c->has_coop_i8 || c->has_xmx_i8)
            c->mat_right = probe_tier(c, PK_VK_TIER_2_Q8_DOT4X8, c->has_coop_i8 ? 1 : 2, &ex, 1) > 0.0 && ex;
        else
            c->mat_right = c->has_coop_f16 && probe_tier(c, PK_VK_TIER_1_W8A16, 0, NULL, 1) > 0.0;
    }
    return c->mat_right && !c->lost;
}

int pk_vk_ensure_model_pipes(pk_vk_ctx *c, int which, int tier) {
    if (!c || !c->dev) return -1;
    vk_lock();
    /* A weight upload may have lost this device before the tier 2 retry. */
    if (c->lost) {
        vk_unlock();
        return -1;
    }
    int ok = 1;
    int all_gemm = (which == PK_VK_PIPES_ALL);
    if ((all_gemm || tier == PK_VK_TIER_1_W8A16) && c->has_coop_f16 && c->has_fp16 && !c->pipes.gemm_t1.pipe) {
        if (pk_vk_pipe_create(c, &c->pipes.gemm_t1, pk_spv_gemm_w8a16_t1, sizeof pk_spv_gemm_w8a16_t1,
                              4, sizeof(pk_vk_pc_gemm), 32u) != 0)
            ok = 0;
    }
    if ((all_gemm || tier == PK_VK_TIER_2_Q8_DOT4X8) && c->has_dot4x8 && !c->pipes.gemm_t2.pipe) {
        if (pk_vk_pipe_create(c, &c->pipes.gemm_t2, pk_spv_gemm_q8_t2, sizeof pk_spv_gemm_q8_t2,
                              5, sizeof(pk_vk_pc_gemm), 0) != 0)
            ok = 0;
    }
    if ((all_gemm || (tier == PK_VK_TIER_2_Q8_DOT4X8 && c->use_t2_wmma == 1))
        && c->has_coop_i8 && !c->pipes.gemm_t2_wmma.pipe) {
        if (pk_vk_pipe_create(c, &c->pipes.gemm_t2_wmma, pk_spv_gemm_q8_t2_wmma, sizeof pk_spv_gemm_q8_t2_wmma,
                              5, sizeof(pk_vk_pc_gemm), 32u) != 0)
            ok = 0;
    }
    if ((all_gemm || (tier == PK_VK_TIER_2_Q8_DOT4X8 && c->use_t2_wmma == 2))
        && c->has_xmx_i8 && !c->pipes.gemm_t2_xmx.pipe) {
        if (pk_vk_pipe_create(c, &c->pipes.gemm_t2_xmx, pk_spv_gemm_q8_t2_xmx, sizeof pk_spv_gemm_q8_t2_xmx,
                              5, sizeof(pk_vk_pc_gemm), 16u) != 0)
            ok = 0;
    }
    if ((all_gemm || tier == PK_VK_TIER_3_W8A16) && c->has_fp16 && !c->pipes.gemm_t3.pipe) {
        if (pk_vk_pipe_create(c, &c->pipes.gemm_t3, pk_spv_gemm_w8a16_t3, sizeof pk_spv_gemm_w8a16_t3,
                              4, sizeof(pk_vk_pc_gemm), 0) != 0)
            ok = 0;
    }
    if (ok && !c->pipes.layernorm.pipe
        && pk_vk_pipe_create(c, &c->pipes.layernorm, pk_spv_layernorm, sizeof pk_spv_layernorm,
                             5, sizeof(pk_vk_pc_ln), 0) != 0) ok = 0;
    if (ok && !c->pipes.quant_cast.pipe
        && pk_vk_pipe_create(c, &c->pipes.quant_cast, pk_spv_quant_cast, sizeof pk_spv_quant_cast,
                             3, sizeof(pk_vk_pc_qcast), 0) != 0) ok = 0;
    if (which & (PK_VK_PIPES_ASR | PK_VK_PIPES_COHERE)) {
        if (ok && !c->pipes.conv3x3s2.pipe
            && pk_vk_pipe_create(c, &c->pipes.conv3x3s2, pk_spv_conv3x3s2, sizeof pk_spv_conv3x3s2,
                                 3, sizeof(pk_vk_pc_conv2d), 0) != 0) ok = 0;
        if (ok && !c->pipes.conv_glu_dw.pipe
            && pk_vk_pipe_create(c, &c->pipes.conv_glu_dw, pk_spv_conv_glu_dw, sizeof pk_spv_conv_glu_dw,
                                 5, sizeof(pk_vk_pc_gludw), 0) != 0) ok = 0;
    }
    if (which & PK_VK_PIPES_ASR) {
        if (ok && !c->pipes.pos_emb.pipe
            && pk_vk_pipe_create(c, &c->pipes.pos_emb, pk_spv_pos_emb, sizeof pk_spv_pos_emb,
                                 2, sizeof(pk_vk_pc_pos), 0) != 0) ok = 0;
        if (ok && !c->pipes.rel_attn.pipe
            && pk_vk_pipe_create(c, &c->pipes.rel_attn, pk_spv_rel_attn, sizeof pk_spv_rel_attn,
                                 6, sizeof(pk_vk_pc_relattn), 0) != 0) ok = 0;
        if (ok && c->has_coop_f16 && c->has_fp16 && c->has_subg_shuffle
            && (c->subg_size == 32u || c->has_subg_ctrl) && !c->pipes.rel_attn_wmma.pipe
            && matrices_right(c)) {
            /* Optional FP16 WMMA relative attention (dk == 128); falls back to rel_attn. */
            if (pk_vk_pipe_create(c, &c->pipes.rel_attn_wmma,
                                  pk_spv_rel_attn_wmma, sizeof pk_spv_rel_attn_wmma,
                                  8, sizeof(pk_vk_pc_relattn_wmma), 32u) == 0)
                c->pipes.rel_attn_bq = 64u;
        } else if (ok && c->has_xmx_f16 && c->has_fp16 && c->has_subg_shuffle
                   && (c->subg_size == 16u || c->has_subg_ctrl_16) && !c->pipes.rel_attn_wmma.pipe
                   && matrices_right(c)) {
            /* Optional Intel XMX FP16 relative attention (dk == 128, BQ=32). */
            if (pk_vk_pipe_create(c, &c->pipes.rel_attn_wmma,
                                  pk_spv_rel_attn_xmx, sizeof pk_spv_rel_attn_xmx,
                                  8, sizeof(pk_vk_pc_relattn_wmma), 16u) == 0)
                c->pipes.rel_attn_bq = 32u;
        }
    }
    if (which & PK_VK_PIPES_DIAR) {
        if (ok && !c->pipes.rope_attn.pipe
            && pk_vk_pipe_create(c, &c->pipes.rope_attn, pk_spv_rope_attn, sizeof pk_spv_rope_attn,
                                 6, sizeof(pk_vk_pc_ropeattn), 0) != 0) ok = 0;
        if (ok && !c->pipes.diar_ops.pipe
            && pk_vk_pipe_create(c, &c->pipes.diar_ops, pk_spv_diar_ops, sizeof pk_spv_diar_ops,
                                 2, sizeof(pk_vk_pc_diarop), 0) != 0) ok = 0;
    }
    if (which & PK_VK_PIPES_COHERE) {
        if (ok && !c->pipes.cohere_swiglu.pipe
            && pk_vk_pipe_create(c, &c->pipes.cohere_swiglu, pk_spv_cohere_swiglu, sizeof pk_spv_cohere_swiglu,
                                 5, sizeof(pk_vk_pc_swiglu), 0) != 0) ok = 0;
        if (ok && !c->pipes.cohere_qknorm_rope.pipe
            && pk_vk_pipe_create(c, &c->pipes.cohere_qknorm_rope, pk_spv_cohere_qknorm_rope, sizeof pk_spv_cohere_qknorm_rope,
                                 5, sizeof(pk_vk_pc_co_qk), 0) != 0) ok = 0;
        if (ok && !c->pipes.cohere_attn.pipe
            && pk_vk_pipe_create(c, &c->pipes.cohere_attn, pk_spv_cohere_attn, sizeof pk_spv_cohere_attn,
                                 4, sizeof(pk_vk_pc_co_attn), 0) != 0) ok = 0;
        if (ok && c->has_fp16 && c->has_subg_shuffle
            && ((c->has_coop_f16 && (c->subg_size == 32u || c->has_subg_ctrl))
                || (c->has_xmx_f16 && (c->subg_size == 16u || c->has_subg_ctrl_16)))
            && (!c->pipes.cohere_attn_wmma96.pipe || !c->pipes.cohere_attn_wmma160.pipe)
            && matrices_right(c)) {
            const int use_xmx = !c->has_coop_f16;
            const uint32_t *cspv = use_xmx ? pk_spv_cohere_attn_xmx : pk_spv_cohere_attn_wmma;
            const size_t csz = use_xmx ? sizeof pk_spv_cohere_attn_xmx : sizeof pk_spv_cohere_attn_wmma;
            const uint32_t req_sg = use_xmx ? 16u : 32u;
            const VkSpecializationMapEntry ent = { 0, 0, sizeof(uint32_t) };
            if (!c->pipes.cohere_attn_wmma96.pipe) {
                uint32_t dk96 = 96u;
                const VkSpecializationInfo sp = { 1, &ent, sizeof dk96, &dk96 };
                (void)pipe_create_spec(c, &c->pipes.cohere_attn_wmma96, cspv, csz,
                                       6, sizeof(pk_vk_pc_co_attn_wmma), req_sg, &sp);
            }
            if (!c->pipes.cohere_attn_wmma160.pipe) {
                uint32_t dk160 = 160u;
                const VkSpecializationInfo sp = { 1, &ent, sizeof dk160, &dk160 };
                (void)pipe_create_spec(c, &c->pipes.cohere_attn_wmma160, cspv, csz,
                                       6, sizeof(pk_vk_pc_co_attn_wmma), req_sg, &sp);
            }
        }
    }
    if ((which & (PK_VK_PIPES_DEC | PK_VK_PIPES_QWEN)) && c->has_dot4x8 && c->has_subg_shuffle) {
        if (ok && !c->pipes.cohere_swiglu.pipe
            && pk_vk_pipe_create(c, &c->pipes.cohere_swiglu, pk_spv_cohere_swiglu, sizeof pk_spv_cohere_swiglu,
                                 5, sizeof(pk_vk_pc_swiglu), 0) != 0) ok = 0;
        if (ok && !c->pipes.dec_q8_gemm.pipe
            && pk_vk_pipe_create(c, &c->pipes.dec_q8_gemm, pk_spv_dec_q8_gemm, sizeof pk_spv_dec_q8_gemm,
                                 5, sizeof(pk_vk_pc_gemm), 0) != 0) ok = 0;
        if (ok && !c->pipes.dec_q8_qkv.pipe
            && pk_vk_pipe_create(c, &c->pipes.dec_q8_qkv, pk_spv_dec_q8_qkv, sizeof pk_spv_dec_q8_qkv,
                                 7, sizeof(pk_vk_pc_dec_qkv), 0) != 0) ok = 0;
        if (ok && !c->pipes.dec_q8_pair.pipe
            && pk_vk_pipe_create(c, &c->pipes.dec_q8_pair, pk_spv_dec_q8_pair, sizeof pk_spv_dec_q8_pair,
                                 6, sizeof(pk_vk_pc_dec_pair), 0) != 0) ok = 0;
        if (ok && !c->pipes.dec_embed.pipe
            && pk_vk_pipe_create(c, &c->pipes.dec_embed, pk_spv_dec_embed, sizeof pk_spv_dec_embed,
                                 8, sizeof(pk_vk_pc_dec_embed), 0) != 0) ok = 0;
        if (ok && !c->pipes.dec_util.pipe
            && pk_vk_pipe_create(c, &c->pipes.dec_util, pk_spv_dec_util, sizeof pk_spv_dec_util,
                                 4, sizeof(pk_vk_pc_dec_util), 0) != 0) ok = 0;
        if (ok && !c->pipes.dec_kv_store.pipe
            && pk_vk_pipe_create(c, &c->pipes.dec_kv_store, pk_spv_dec_kv_store, sizeof pk_spv_dec_kv_store,
                                 11, sizeof(pk_vk_pc_dec_kv), 0) != 0) ok = 0;
        if (ok && !c->pipes.dec_attn_q8.pipe
            && pk_vk_pipe_create(c, &c->pipes.dec_attn_q8, pk_spv_dec_attn_q8, sizeof pk_spv_dec_attn_q8,
                                 9, sizeof(pk_vk_pc_dec_attn), 0) != 0) ok = 0;
        if (ok && !c->pipes.dec_attn_reduce.pipe
            && pk_vk_pipe_create(c, &c->pipes.dec_attn_reduce, pk_spv_dec_attn_reduce, sizeof pk_spv_dec_attn_reduce,
                                 3, sizeof(pk_vk_pc_dec_red), 0) != 0) ok = 0;
    }
    if ((which & PK_VK_PIPES_QWEN) && c->has_dot4x8 && c->has_subg_shuffle) {
        if (ok && !c->pipes.qw_prefill_attn.pipe
            && pk_vk_pipe_create(c, &c->pipes.qw_prefill_attn, pk_spv_qw_prefill_attn, sizeof pk_spv_qw_prefill_attn,
                                 5, sizeof(pk_vk_pc_pf_attn), 0) != 0) ok = 0;
        if (ok && c->has_coop_f16 && c->has_fp16 && (c->subg_size == 32u || c->has_subg_ctrl)
            && !c->pipes.qw_prefill_attn_wmma.pipe && matrices_right(c)) {
            /* Optional FP16 WMMA FlashAttention; silently falls back to scalar qw_prefill_attn. */
            (void)pk_vk_pipe_create(c, &c->pipes.qw_prefill_attn_wmma,
                                    pk_spv_qw_prefill_attn_wmma, sizeof pk_spv_qw_prefill_attn_wmma,
                                    5, sizeof(pk_vk_pc_pf_attn), 32u);
        } else if (ok && c->has_xmx_f16 && c->has_fp16 && (c->subg_size == 16u || c->has_subg_ctrl_16)
                   && !c->pipes.qw_prefill_attn_wmma.pipe && matrices_right(c)) {
            /* Optional Intel XMX FP16 FlashAttention; falls back to scalar qw_prefill_attn. */
            (void)pk_vk_pipe_create(c, &c->pipes.qw_prefill_attn_wmma,
                                    pk_spv_qw_prefill_attn_xmx, sizeof pk_spv_qw_prefill_attn_xmx,
                                    5, sizeof(pk_vk_pc_pf_attn), 16u);
        }
        if (ok && !c->pipes.qw_enc_ops.pipe
            && pk_vk_pipe_create(c, &c->pipes.qw_enc_ops, pk_spv_qw_enc_ops, sizeof pk_spv_qw_enc_ops,
                                 7, sizeof(pk_vk_pc_qw_enc_ops), 0) != 0) ok = 0;
        if (ok && !c->pipes.qw_enc_attn.pipe
            && pk_vk_pipe_create(c, &c->pipes.qw_enc_attn, pk_spv_qw_enc_attn, sizeof pk_spv_qw_enc_attn,
                                 3, sizeof(pk_vk_pc_qw_enc_attn), 0) != 0) ok = 0;
        if (ok && c->has_xmx_f16 && c->has_fp16 && (c->subg_size == 16u || c->has_subg_ctrl_16)
            && !c->pipes.qw_enc_attn_xmx.pipe && matrices_right(c)) {
            (void)pk_vk_pipe_create(c, &c->pipes.qw_enc_attn_xmx,
                                    pk_spv_qw_enc_attn_xmx, sizeof pk_spv_qw_enc_attn_xmx,
                                    3, sizeof(pk_vk_pc_qw_enc_attn), 16u);
        }
    }
    if (which & PK_VK_PIPES_GIGAAM) {
        if (ok && !c->pipes.gigaam_fe_conv.pipe
            && pk_vk_pipe_create(c, &c->pipes.gigaam_fe_conv, pk_spv_gigaam_fe_conv, sizeof pk_spv_gigaam_fe_conv,
                                 3, sizeof(pk_vk_pc_ga_fe), 0) != 0) ok = 0;
        if (ok && !c->pipes.gigaam_qkv_rope.pipe
            && pk_vk_pipe_create(c, &c->pipes.gigaam_qkv_rope, pk_spv_gigaam_qkv_rope, sizeof pk_spv_gigaam_qkv_rope,
                                 4, sizeof(pk_vk_pc_ga_qkv), 0) != 0) ok = 0;
        if (ok && !c->pipes.gigaam_attn.pipe
            && pk_vk_pipe_create(c, &c->pipes.gigaam_attn, pk_spv_gigaam_attn, sizeof pk_spv_gigaam_attn,
                                 3, sizeof(pk_vk_pc_ga_attn), 0) != 0) ok = 0;
        if (ok && !c->pipes.gigaam_conv.pipe
            && pk_vk_pipe_create(c, &c->pipes.gigaam_conv, pk_spv_gigaam_conv, sizeof pk_spv_gigaam_conv,
                                 5, sizeof(pk_vk_pc_ga_conv), 0) != 0) ok = 0;
        if (ok && !c->pipes.gigaam_post.pipe
            && pk_vk_pipe_create(c, &c->pipes.gigaam_post, pk_spv_gigaam_post, sizeof pk_spv_gigaam_post,
                                 6, sizeof(pk_vk_pc_ga_post), 0) != 0) ok = 0;
    }
    if (ok && which == PK_VK_PIPES_ALL) c->pipes.ready = 1;
    vk_unlock();
    return ok ? 0 : -1;
}

int pk_vk_ensure_pipes(pk_vk_ctx *c) {
    return pk_vk_ensure_model_pipes(c, PK_VK_PIPES_ALL, 0);
}

/* ------------------------------------------------ per-device open & probe --- */

static int has_device_ext(pk_vk_ctx *c, VkPhysicalDevice phys, const char *want) {
    if (!c->vkEnumerateDeviceExtensionProperties) return 0;
    uint32_t n = 0;
    if (c->vkEnumerateDeviceExtensionProperties(phys, NULL, &n, NULL) != VK_SUCCESS || n == 0)
        return 0;
    VkExtensionProperties *exts = malloc(n * sizeof *exts);
    if (!exts) return 0;
    int found = 0;
    if (c->vkEnumerateDeviceExtensionProperties(phys, NULL, &n, exts) == VK_SUCCESS) {
        for (uint32_t i = 0; i < n; i++) {
            if (!strcmp(exts[i].extensionName, want)) { found = 1; break; }
        }
    }
    free(exts);
    return found;
}

static void destroy_device_only(pk_vk_ctx *c) {
    if (!c->dev || c->lost) return;
    if (c->vkDeviceWaitIdle) c->vkDeviceWaitIdle(c->dev);
    free_pipes_locked(c);
    pk_vk_buf_free(c, &c->done_src);
    pk_vk_buf_free(c, &c->done_dst);
    if (c->xfer_fen)  { c->vkDestroyFence(c->dev, c->xfer_fen, NULL); c->xfer_fen = 0; }
    if (c->xfer_pool) { c->vkDestroyCommandPool(c->dev, c->xfer_pool, NULL); c->xfer_pool = 0; c->xfer_cmd = NULL; }
    c->vkDestroyDevice(c->dev, NULL);
    c->dev = NULL;
    c->queue = NULL;
    if (c->q_lock) { pk_lock_free(c->q_lock); c->q_lock = NULL; }
}

/* The memory types a device's buffers take: *dev_mt for what its shaders
 * read, *host_mt for what the CPU maps (UINT32_MAX where it has none).
 * Returns 1 for a GPU that shares the CPU's memory, where one type serves
 * both, and 0 for one with memory of its own. */
static int mem_types(const VkPhysicalDeviceMemoryProperties *mp, uint32_t device_type,
                     uint32_t *dev_mt_out, uint32_t *host_mt_out) {
    uint32_t dev_mt = UINT32_MAX, host_mt = UINT32_MAX;
    int is_unified = 0;
    if (device_type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
        /* Avoid trapping on small 256 MB BAR / UMA apertures exposed by Windows
         * AMD WDDM drivers (e.g., Radeon 780M/880M) when a multi-GB unified
         * heap is available beside them. */
        uint64_t max_heap = 0;
        for (uint32_t i = 0; i < mp->memoryHeapCount; i++) {
            if (mp->memoryHeaps[i].size > max_heap)
                max_heap = mp->memoryHeaps[i].size;
        }
        uint64_t min_dev = max_heap / 2u;
        if (min_dev > ((uint64_t)1024u << 20))
            min_dev = (uint64_t)1024u << 20; /* skip 256-512 MB BAR/UMA, keep >=1 GB UMA */
        host_mt = find_mem_type_heap(mp, ~0u,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0, min_dev);
        if (host_mt == UINT32_MAX)
            host_mt = find_mem_type_heap(mp, ~0u,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0, 0);
        if (host_mt == UINT32_MAX)
            host_mt = find_mem_type_heap(mp, ~0u,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, 0);

        dev_mt = find_mem_type_heap(mp, ~0u,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0, min_dev);
        if (dev_mt != UINT32_MAX) {
            host_mt = dev_mt;
            is_unified = 1;
        } else {
            /* Unified APUs whose large DEVICE_LOCAL|HOST_VISIBLE heap is
             * write-combined (Linux AMD RADV: Strix Halo, Vega 8): keep dev_mt
             * for GPU buffers and host_mt (HOST_CACHED) for fast CPU readback. */
            dev_mt = find_mem_type_heap(mp, ~0u,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, min_dev);
            if (dev_mt == UINT32_MAX)
                dev_mt = find_mem_type_heap(mp, ~0u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, min_dev);
            if (dev_mt == UINT32_MAX)
                dev_mt = find_mem_type_heap(mp, ~0u,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT, min_dev);
            if (dev_mt == UINT32_MAX)
                dev_mt = host_mt;
            if (dev_mt != UINT32_MAX) {
                if (host_mt == UINT32_MAX)
                    host_mt = dev_mt;
                is_unified = 1;
            }
        }
    }
    if (!is_unified) {
        dev_mt = find_mem_type(mp, ~0u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        host_mt = find_mem_type(mp, ~0u,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
        if (host_mt == UINT32_MAX)
            host_mt = find_mem_type(mp, ~0u,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
        if (dev_mt == UINT32_MAX) {
            dev_mt = host_mt;
            is_unified = 1;
        }
    }
    *dev_mt_out = dev_mt;
    *host_mt_out = host_mt;
    return is_unified;
}

static uint32_t detect_small_uma_mb(const VkPhysicalDeviceMemoryProperties *mp,
                                    uint32_t device_type, uint32_t dev_mt) {
    if (device_type != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || dev_mt == UINT32_MAX)
        return 0u;
    if (mp->memoryTypes[dev_mt].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
        return 0u;
    uint64_t dev_local_max = 0, shared_max = 0;
    for (uint32_t i = 0; i < mp->memoryHeapCount; i++) {
        if (mp->memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            if (mp->memoryHeaps[i].size > dev_local_max)
                dev_local_max = mp->memoryHeaps[i].size;
        } else if (mp->memoryHeaps[i].size > shared_max) {
            shared_max = mp->memoryHeaps[i].size;
        }
    }
    if (dev_local_max > 0 && dev_local_max <= ((uint64_t)512u << 20)
        && shared_max >= ((uint64_t)4096u << 20))
        return (uint32_t)(dev_local_max >> 20);
    return 0u;
}

typedef struct {
    VkPhysicalDeviceProperties       p10;
    VkPhysicalDeviceMemoryProperties mp;
    uint32_t dev_mt, host_mt, qfam, subg_size, small_uma_mb;
    uint64_t vram;
    int      viable;
    int      is_unified;
    int      has_13;
    int      has_mem_budget;
    int      has_fp16;
    int      has_dot;
    int      has_subg_ctrl;
    int      has_subg_ctrl_16;
    int      has_subg_shuffle;
    int      has_coop_f16;
    int      has_coop_i8;
    int      has_xmx_f16;
    int      has_xmx_i8;
} pk_vk_phys_caps;

/* Query physical-device queues, memory heaps, and compute capabilities without
 * creating a logical device. Shared by open_physical_device() and
 * pk_vk_asr_never(). */
static void query_phys_caps(pk_vk_ctx *c, VkPhysicalDevice phys, pk_vk_phys_caps *out) {
    memset(out, 0, sizeof *out);
    out->dev_mt = out->host_mt = out->qfam = UINT32_MAX;
    c->vkGetPhysicalDeviceProperties(phys, &out->p10);
    if (out->p10.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
        return;

    uint32_t api_maj = VK_API_VERSION_MAJOR(out->p10.apiVersion);
    uint32_t api_min = VK_API_VERSION_MINOR(out->p10.apiVersion);
    if (api_maj == 1 && api_min < 2)
        return;

    uint32_t nq = 0;
    c->vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, NULL);
    if (nq == 0 || nq > 64) return;
    VkQueueFamilyProperties qps[64];
    c->vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qps);
    for (uint32_t i = 0; i < nq; i++) {
        if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { out->qfam = i; break; }
    }
    if (out->qfam == UINT32_MAX) return;

    c->vkGetPhysicalDeviceMemoryProperties(phys, &out->mp);
    out->is_unified = mem_types(&out->mp, out->p10.deviceType, &out->dev_mt, &out->host_mt);
    if (out->dev_mt == UINT32_MAX || out->host_mt == UINT32_MAX) return;
    out->vram = out->mp.memoryHeaps[out->mp.memoryTypes[out->dev_mt].heapIndex].size;
    if (out->vram < PK_VK_MIN_VRAM) return;
    out->small_uma_mb = detect_small_uma_mb(&out->mp, out->p10.deviceType, out->dev_mt);

    /* What Vulkan 1.3 adds may be used only where the device and the
     * instance both have it: an instance the loader would create at 1.2
     * only (below, at vkCreateInstance) makes a 1.3 device a 1.2 one for
     * this program, and a 1.3 struct in a chain is then one the driver was
     * never told to expect. */
    out->has_13 = ((api_maj > 1) || (api_min >= 3)) && c->inst_api >= VK_API_VERSION_1_3;
    int has_coop_ext = out->has_13 && has_device_ext(c, phys, "VK_KHR_cooperative_matrix");
    out->has_mem_budget = has_device_ext(c, phys, "VK_EXT_memory_budget");

    VkPhysicalDeviceVulkan13Properties p13 = {0};
    p13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    VkPhysicalDeviceVulkan11Properties p11 = {0};
    p11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    p11.pNext = out->has_13 ? (void *)&p13 : NULL;
    VkPhysicalDeviceProperties2 p2 = {0};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &p11;
    c->vkGetPhysicalDeviceProperties2(phys, &p2);

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm = {0};
    fcm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceVulkan13Features f13 = {0};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    f13.pNext = has_coop_ext ? (void *)&fcm : NULL;
    VkPhysicalDeviceVulkan12Features f12 = {0};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.pNext = out->has_13 ? (void *)&f13 : NULL;
    VkPhysicalDeviceVulkan11Features f11 = {0};
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    f11.pNext = &f12;
    VkPhysicalDeviceFeatures2 f2 = {0};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f11;
    c->vkGetPhysicalDeviceFeatures2(phys, &f2);

    out->has_fp16 = f12.shaderFloat16 && f11.storageBuffer16BitAccess;
    out->has_dot  = out->has_13 && f13.shaderIntegerDotProduct
                 && p13.integerDotProduct4x8BitPackedSignedAccelerated;
    out->has_subg_ctrl = out->has_13 && f13.subgroupSizeControl && f13.computeFullSubgroups
                      && (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)
                      && p13.minSubgroupSize <= 32u && p13.maxSubgroupSize >= 32u;
    out->has_subg_ctrl_16 = out->has_13 && f13.subgroupSizeControl && f13.computeFullSubgroups
                         && (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)
                         && p13.minSubgroupSize <= 16u && p13.maxSubgroupSize >= 16u;
    out->has_subg_shuffle = (p11.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0
                         && (p11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0
                         && p11.subgroupSize >= 8u;
    out->subg_size = p11.subgroupSize ? p11.subgroupSize : 32u;

    /* Cooperative matrix shaders compile to the Vulkan memory model, so both
     * FP16 and INT8 WMMA paths require vulkanMemoryModel (and INT8 also needs
     * shaderInt8). */
    if (out->has_13 && has_coop_ext && fcm.cooperativeMatrix && f12.vulkanMemoryModel
        && c->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
        uint32_t nc = 0;
        if (c->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(phys, &nc, NULL) == VK_SUCCESS && nc > 0 && nc <= 256) {
            VkCooperativeMatrixPropertiesKHR *cm = calloc(nc, sizeof *cm);
            if (cm) {
                for (uint32_t k = 0; k < nc; k++)
                    cm[k].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if (c->vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(phys, &nc, cm) == VK_SUCCESS) {
                    for (uint32_t k = 0; k < nc; k++) {
                        if (cm[k].scope == VK_SCOPE_SUBGROUP_KHR && cm[k].saturatingAccumulation == 0
                            && cm[k].MSize == 16 && cm[k].NSize == 16 && cm[k].KSize == 16
                            && (p11.subgroupSize == 32u || out->has_subg_ctrl)) {
                            if (cm[k].AType == VK_COMPONENT_TYPE_FLOAT16_KHR
                                && cm[k].BType == VK_COMPONENT_TYPE_FLOAT16_KHR
                                && cm[k].CType == VK_COMPONENT_TYPE_FLOAT32_KHR
                                && cm[k].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                out->has_coop_f16 = 1;
                            if (f12.shaderInt8
                                && cm[k].AType == VK_COMPONENT_TYPE_SINT8_KHR
                                && cm[k].BType == VK_COMPONENT_TYPE_SINT8_KHR
                                && cm[k].CType == VK_COMPONENT_TYPE_SINT32_KHR
                                && cm[k].ResultType == VK_COMPONENT_TYPE_SINT32_KHR)
                                out->has_coop_i8 = 1;
                        }
                        if (cm[k].scope == VK_SCOPE_SUBGROUP_KHR && cm[k].saturatingAccumulation == 0
                            && (p11.subgroupSize == 16u || out->has_subg_ctrl_16)) {
                            if (cm[k].MSize == 8 && cm[k].NSize == 16 && cm[k].KSize == 16
                                && cm[k].AType == VK_COMPONENT_TYPE_FLOAT16_KHR
                                && cm[k].BType == VK_COMPONENT_TYPE_FLOAT16_KHR
                                && cm[k].CType == VK_COMPONENT_TYPE_FLOAT32_KHR
                                && cm[k].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                out->has_xmx_f16 = 1;
                            if (f12.shaderInt8
                                && cm[k].MSize == 8 && cm[k].NSize == 16 && cm[k].KSize == 32
                                && cm[k].AType == VK_COMPONENT_TYPE_SINT8_KHR
                                && cm[k].BType == VK_COMPONENT_TYPE_SINT8_KHR
                                && cm[k].CType == VK_COMPONENT_TYPE_SINT32_KHR
                                && cm[k].ResultType == VK_COMPONENT_TYPE_SINT32_KHR)
                                out->has_xmx_i8 = 1;
                        }
                    }
                }
                free(cm);
            }
        }
    }

    if (out->has_dot || out->has_fp16)
        out->viable = 1;
}

static int open_physical_device(pk_vk_ctx *c, VkPhysicalDevice phys) {
    pk_vk_phys_caps cap;
    query_phys_caps(c, phys, &cap);
    if (!cap.viable)
        return -1;

    /* The device is created with the features the shaders use and no
     * others: 16-bit storage and float16 (gemm_w8a16_t1, _t3), the 4x8
     * integer dot product (gemm_q8_t2), the subgroup size the cooperative
     * matrices need, the matrices themselves, shaderInt8 (gemm_q8_t2_wmma),
     * and the memory model their shaders compile to. That list is the
     * capabilities the modules in shaders_spv.h declare, and the validation
     * layer holds it to them: it reports a module whose capability has no
     * feature enabled (gpu/CLIMB.md, 2026-12-12). The structs the driver
     * filled above name everything it has, and handing those back turned all
     * of it on (ray queries, descriptor indexing, the rest): legal, and a
     * larger surface than this program has any use for. */
    int has_coop_any = cap.has_coop_f16 || cap.has_coop_i8 || cap.has_xmx_f16 || cap.has_xmx_i8;
    int has_subg_any = cap.has_subg_ctrl || cap.has_subg_ctrl_16;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR ecm = {0};
    ecm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    ecm.cooperativeMatrix = has_coop_any ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceVulkan13Features e13 = {0};
    e13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    e13.pNext = has_coop_any ? (void *)&ecm : NULL;
    e13.shaderIntegerDotProduct = cap.has_dot ? VK_TRUE : VK_FALSE;
    e13.subgroupSizeControl = has_subg_any ? VK_TRUE : VK_FALSE;
    e13.computeFullSubgroups = has_subg_any ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceVulkan12Features e12 = {0};
    e12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    e12.pNext = cap.has_13 ? (void *)&e13 : NULL;
    e12.shaderFloat16 = cap.has_fp16 ? VK_TRUE : VK_FALSE;
    e12.shaderInt8 = (cap.has_coop_i8 || cap.has_xmx_i8) ? VK_TRUE : VK_FALSE;
    e12.vulkanMemoryModel = has_coop_any ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceVulkan11Features e11 = {0};
    e11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    e11.pNext = &e12;
    e11.storageBuffer16BitAccess = cap.has_fp16 ? VK_TRUE : VK_FALSE;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = cap.qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    const char *exts[1] = { "VK_KHR_cooperative_matrix" };
    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &e11;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (has_coop_any) {
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts;
    }

    c->phys = phys;
    if (c->vkCreateDevice(phys, &dci, NULL, &c->dev) != VK_SUCCESS) {
        c->dev = NULL;
        return -1;
    }
    if (load_device_procs(c) != 0) {
        c->vkDestroyDevice(c->dev, NULL);
        c->dev = NULL;
        return -1;
    }

    c->vkGetDeviceQueue(c->dev, cap.qfam, 0, &c->queue);
    c->q_lock = pk_lock_new();
    if (!c->q_lock) {
        destroy_device_only(c);
        return -1;
    }
    c->qfam = cap.qfam;
    c->api_version = cap.p10.apiVersion;
    c->dev_type = cap.p10.deviceType;
    c->device_id = cap.p10.deviceID;
    c->vendor_id = cap.p10.vendorID;
    c->subg_size = cap.subg_size;
    c->max_ssbo_range = cap.p10.maxStorageBufferRange;
    c->vram_bytes = cap.vram;
    c->dev_heap_idx = cap.mp.memoryTypes[cap.dev_mt].heapIndex;
    c->is_unified = cap.is_unified;
    c->is_iris_xe = cap.is_unified && cap.p10.vendorID == 0x8086u && !cap.has_xmx_i8
                 && strstr(cap.p10.deviceName, "Xe Graphics") != NULL;
    c->has_mem_budget = cap.has_mem_budget;
    c->dev_mem_type = cap.dev_mt;
    c->dev_mem_flags = cap.mp.memoryTypes[cap.dev_mt].propertyFlags;
    c->host_mem_type = cap.host_mt;
    c->host_mem_flags = cap.mp.memoryTypes[cap.host_mt].propertyFlags;
    c->small_uma_mb = cap.small_uma_mb;
    c->has_dot4x8 = cap.has_dot;
    c->has_fp16 = cap.has_fp16;
    c->has_coop_f16 = cap.has_coop_f16;
    c->mat_asked = c->mat_right = 0;        /* another device's answer is not this one's */
    c->has_coop_i8 = cap.has_coop_i8;
    c->has_xmx_f16 = cap.has_xmx_f16;
    c->has_xmx_i8 = cap.has_xmx_i8;
    c->has_subg_ctrl = cap.has_subg_ctrl;
    c->has_subg_ctrl_16 = cap.has_subg_ctrl_16;
    c->has_subg_shuffle = cap.has_subg_shuffle;

    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = cap.qfam;
    if (c->vkCreateCommandPool(c->dev, &cpci, NULL, &c->xfer_pool) != VK_SUCCESS) {
        destroy_device_only(c);
        return -1;
    }
    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = c->xfer_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (c->vkAllocateCommandBuffers(c->dev, &cbai, &c->xfer_cmd) != VK_SUCCESS
        || c->vkCreateFence(c->dev, &fci, NULL, &c->xfer_fen) != VK_SUCCESS) {
        destroy_device_only(c);
        return -1;
    }
    return 0;
}

uint64_t pk_vk_avail_bytes(pk_vk_ctx *c) {
    if (!c || !c->phys) return 0;
    uint64_t avail = c->vram_bytes;
    if (c->has_mem_budget && c->vkGetPhysicalDeviceMemoryProperties2
        && c->dev_heap_idx < VK_MAX_MEMORY_HEAPS) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb = {0};
        mb.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 mp2 = {0};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        mp2.pNext = &mb;
        c->vkGetPhysicalDeviceMemoryProperties2(c->phys, &mp2);
        uint64_t bud = mb.heapBudget[c->dev_heap_idx];
        uint64_t use = mb.heapUsage[c->dev_heap_idx];
        if (bud > 0) {
            uint64_t rem = bud > use ? bud - use : 0;
            if (rem < avail) avail = rem;
        }
    }
    /* On unified memory, also clamp to actual OS available RAM (e.g. a sibling
     * CUDA/vLLM worker holding host RAM that Vulkan's heap budget does not count). */
    if (c->is_unified) {
#ifdef _WIN32
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof ms;
        if (GlobalMemoryStatusEx(&ms) && ms.ullAvailPhys > 0 && ms.ullAvailPhys < avail)
            avail = ms.ullAvailPhys;
#elif defined(__linux__)
        FILE *f = fopen("/proc/meminfo", "r");
        if (f) {
            char line[128];
            while (fgets(line, sizeof line, f)) {
                unsigned long long kb = 0;
                if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                    uint64_t os_avail = (uint64_t)kb * 1024ull;
                    if (os_avail < avail) avail = os_avail;
                    break;
                }
            }
            fclose(f);
        }
#endif
    }
    return avail;
}

/* Probe a single tier on open device `c`: runs a correctness/exactness check
 * (64x64x64, or 144x64x144 for INT8 WMMA so both interior L1-direct and edge
 * paths are verified), then (unless `sanity_only` is set for a table-verified
 * unified GPU) times 4096x1024 T=256. Returns measured GMAC/s (or 1.0 when
 * `sanity_only` passes), or 0.0 on failure. */
static double probe_tier(pk_vk_ctx *c, int tier, int t2_wmma, int *exact_out, int sanity_only) {
    if (exact_out) *exact_out = 0;
    if (c->lost) return 0.0;        /* an earlier tier failed */

    const uint32_t *spv = NULL;
    size_t spv_sz = 0;
    uint32_t nb = 0, req_subg = 0;
    if (tier == PK_VK_TIER_1_W8A16) {
        if (!c->has_coop_f16 || !c->has_fp16) return 0.0;
        spv = pk_spv_gemm_w8a16_t1; spv_sz = sizeof pk_spv_gemm_w8a16_t1;
        nb = 4; req_subg = 32u;
    } else if (tier == PK_VK_TIER_2_Q8_DOT4X8) {
        if (t2_wmma == 1) {
            if (!c->has_coop_i8) return 0.0;
            spv = pk_spv_gemm_q8_t2_wmma; spv_sz = sizeof pk_spv_gemm_q8_t2_wmma;
            nb = 5; req_subg = 32u;
        } else if (t2_wmma == 2) {
            if (!c->has_xmx_i8) return 0.0;
            spv = pk_spv_gemm_q8_t2_xmx; spv_sz = sizeof pk_spv_gemm_q8_t2_xmx;
            nb = 5; req_subg = 16u;
        } else {
            if (!c->has_dot4x8) return 0.0;
            spv = pk_spv_gemm_q8_t2; spv_sz = sizeof pk_spv_gemm_q8_t2;
            nb = 5; req_subg = 0;
        }
    } else if (tier == PK_VK_TIER_3_W8A16) {
        if (!c->has_fp16) return 0.0;
        spv = pk_spv_gemm_w8a16_t3; spv_sz = sizeof pk_spv_gemm_w8a16_t3;
        nb = 4; req_subg = 0;
    } else {
        return 0.0;
    }

    pk_vk_pipe pipe;
    if (pk_vk_pipe_create(c, &pipe, spv, spv_sz, nb, sizeof(pk_vk_pc_gemm), req_subg) != 0)
        return 0.0;

    const uint32_t sR = t2_wmma ? 144u : 64u;
    const uint32_t sK = 64u;
    const uint32_t sT = t2_wmma ? 144u : 64u;
    const uint32_t R = sanity_only ? sR : 4096u;
    const uint32_t K = sanity_only ? sK : 1024u;
    const uint32_t T = sanity_only ? sT : 256u;
    int is_fp16 = (tier != PK_VK_TIER_2_Q8_DOT4X8);
    pk_vk_buf bw = {0}, bf = {0}, ba = {0}, bad = {0}, bo = {0};
    int ok = 0;
    if (pk_vk_buf_alloc(c, &bw,  (VkDeviceSize)R * K * (is_fp16 ? 2u : 1u), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) == 0
        && pk_vk_buf_alloc(c, &bf,  (VkDeviceSize)R * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) == 0
        && pk_vk_buf_alloc(c, &ba,  (VkDeviceSize)T * K * (is_fp16 ? 2u : 1u),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) == 0
        && pk_vk_buf_alloc(c, &bo,  (VkDeviceSize)T * R * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) == 0
        && (is_fp16
            || pk_vk_buf_alloc(c, &bad, (VkDeviceSize)T * (K / 32u) * 4u,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) == 0))
        ok = 1;

    VkDescriptorPool dp = 0;
    VkDescriptorSet  ds = 0;
    if (ok) {
        VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nb };
        VkDescriptorPoolCreateInfo dpci = {0};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        VkDescriptorSetAllocateInfo dsai = {0};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorSetCount = 1; dsai.pSetLayouts = &pipe.dsl;
        if (c->vkCreateDescriptorPool(c->dev, &dpci, NULL, &dp) != VK_SUCCESS) ok = 0;
        else {
            dsai.descriptorPool = dp;
            if (c->vkAllocateDescriptorSets(c->dev, &dsai, &ds) != VK_SUCCESS) ok = 0;
        }
    }

    double gmac = 0.0;
    if (ok) {
        VkDescriptorBufferInfo dbi[5];
        VkWriteDescriptorSet   wds[5];
        VkBuffer bufs[5];
        if (tier == PK_VK_TIER_2_Q8_DOT4X8) {
            bufs[0] = bw.buf; bufs[1] = bf.buf; bufs[2] = ba.buf; bufs[3] = bad.buf; bufs[4] = bo.buf;
        } else {
            bufs[0] = bw.buf; bufs[1] = bf.buf; bufs[2] = ba.buf; bufs[3] = bo.buf;
        }
        for (uint32_t i = 0; i < nb; i++) {
            dbi[i] = (VkDescriptorBufferInfo){ bufs[i], 0, VK_WHOLE_SIZE };
            memset(&wds[i], 0, sizeof wds[i]);
            wds[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wds[i].dstSet = ds; wds[i].dstBinding = i; wds[i].descriptorCount = 1;
            wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wds[i].pBufferInfo = &dbi[i];
        }
        c->vkUpdateDescriptorSets(c->dev, nb, wds, 0, NULL);

        /* Correctness sanity check (also verifies Tier 2 bit-exactness!) */
        int8_t   *hw   = malloc((size_t)sR * sK);
        uint16_t *hw16 = is_fp16 ? malloc((size_t)sR * sK * sizeof(uint16_t)) : NULL;
        float    *hws  = malloc((size_t)sR * sizeof(float));
        int8_t   *haq  = malloc((size_t)sT * sK);
        float    *had  = malloc((size_t)sT * 2u * sizeof(float));
        uint16_t *ha16 = is_fp16 ? malloc((size_t)sT * sK * sizeof(uint16_t)) : NULL;
        float    *hout = malloc((size_t)sT * sR * sizeof(float));
        int sane = 0;
        if (hw && hws && haq && had && hout && (!is_fp16 || (hw16 && ha16))) {
        uint32_t st = 0x12345678u;
        for (uint32_t i = 0; i < sR * sK; i++) { st = st * 1664525u + 1013904223u; hw[i] = (int8_t)((int)(st >> 24) - 128); }
        for (uint32_t i = 0; i < sR; i++) { st = st * 1664525u + 1013904223u; hws[i] = ((st & 0xffffu) / 65535.0f - 0.5f) * 0.02f; }
        if (is_fp16) {
            for (uint32_t r = 0; r < sR; r++) {
                uint32_t p = r / 16u, l = r % 16u, sK4 = sK / 4u;
                for (uint32_t k = 0; k < sK; k++) {
                    int8_t qv = hw[(p * sK4 + k / 4u) * 64u + l * 4u + (k % 4u)];
                    uint16_t fv = pk_f32_to_f16((float)qv * hws[r]);
                    if (tier == PK_VK_TIER_3_W8A16)
                        hw16[k * sR + r] = fv;   /* Tier 3 uses transposed [K][R] */
                    else
                        hw16[r * sK + k] = fv;   /* Tier 1 uses row-major [R][K] */
                }
            }
        }
        for (uint32_t i = 0; i < sT * sK; i++) {
            st = st * 1664525u + 1013904223u;
            haq[i] = (int8_t)((int)(st >> 24) - 128);
            if (is_fp16) ha16[i] = pk_f32_to_f16((float)haq[i] * 0.01f);
        }
        for (uint32_t i = 0; i < sT * 2u; i++) { st = st * 1664525u + 1013904223u; had[i] = ((st & 0xffffu) / 65535.0f) * 0.05f; }

        int up;
        if (!is_fp16) {
            up = pk_vk_buf_upload(c, &bw, hw, (VkDeviceSize)sR * sK, 0) == 0
              && pk_vk_buf_upload(c, &bf, hws, (VkDeviceSize)sR * sizeof(float), 0) == 0
              && pk_vk_buf_upload(c, &ba, haq, (VkDeviceSize)sT * sK, 0) == 0
              && pk_vk_buf_upload(c, &bad, had, (VkDeviceSize)sT * 2u * sizeof(float), 0) == 0;
        } else {
            up = pk_vk_buf_upload(c, &bw, hw16, (VkDeviceSize)sR * sK * sizeof(uint16_t), 0) == 0
              && pk_vk_buf_upload(c, &bf, hws, (VkDeviceSize)sR * sizeof(float), 0) == 0
              && pk_vk_buf_upload(c, &ba, ha16, (VkDeviceSize)sT * sK * sizeof(uint16_t), 0) == 0;
        }

        if (up) {
            pk_vk_pc_gemm pc = { sR, sK, sT, sR, 0, 0, 0, 0 };
            pk_vk_grid sg = t2_wmma
                ? (pk_vk_grid){ (sR + 127u) / 128u, (sT + 127u) / 128u }
                : pk_vk_gemm_grid(&pipe, sR, sT);
            pk_lock_take(c->q_lock);
            c->vkResetCommandBuffer(c->xfer_cmd, 0);
            VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                            VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL };
            c->vkBeginCommandBuffer(c->xfer_cmd, &bi);
            c->vkCmdBindPipeline(c->xfer_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe);
            c->vkCmdBindDescriptorSets(c->xfer_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pl, 0, 1, &ds, 0, NULL);
            c->vkCmdPushConstants(c->xfer_cmd, pipe.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(c->xfer_cmd, sg.x, sg.y, 1u);
            pk_vk_barrier_compute_to_host(c, c->xfer_cmd);
            c->vkEndCommandBuffer(c->xfer_cmd);
            VkResult vr = pk_vk_submit_locked(c, c->xfer_cmd, c->xfer_fen);
            pk_lock_give(c->q_lock);

            if (vr == VK_SUCCESS && pk_vk_buf_download(c, hout, &bo, (VkDeviceSize)sT * sR * sizeof(float), 0) == 0) {
                int bit_diffs = 0, bad_num = 0;
                float max_err = 0.0f, max_ref = 1e-6f;
                uint32_t sK4 = sK / 4u;
                for (uint32_t t = 0; t < sT; t++) {
                    for (uint32_t r = 0; r < sR; r++) {
                        uint32_t p = r / 16u, l = r % 16u;
                        float refv = 0.0f;
                        if (tier == PK_VK_TIER_2_Q8_DOT4X8) {
                            float acc = 0.0f;
                            for (uint32_t b = 0; b < 2u; b++) {
                                int32_t s = 0;
                                for (uint32_t k = b * 32u; k < (b + 1u) * 32u; k++)
                                    s += (int32_t)hw[(p * sK4 + k / 4u) * 64u + l * 4u + (k % 4u)]
                                       * (int32_t)haq[t * sK + k];
                                acc = pk_fmaf((float)s, had[t * 2u + b], acc);
                            }
                            refv = acc * hws[r];
                        } else {
                            float acc = 0.0f;
                            for (uint32_t k = 0; k < sK; k++) {
                                uint16_t wv = (tier == PK_VK_TIER_3_W8A16) ? hw16[k * sR + r] : hw16[r * sK + k];
                                acc += pk_f16_to_f32(wv) * pk_f16_to_f32(ha16[t * sK + k]);
                            }
                            refv = acc;
                        }
                        float got = hout[t * sR + r];
                        if (!isfinite(got)) bad_num++;
                        uint32_t u0, u1;
                        memcpy(&u0, &refv, 4); memcpy(&u1, &got, 4);
                        if (u0 != u1) bit_diffs++;
                        float d = fabsf(refv - got);
                        if (d > max_err) max_err = d;
                        if (fabsf(refv) > max_ref) max_ref = fabsf(refv);
                    }
                }
                if (bad_num == 0 && (max_err / max_ref) < 2e-2f) {
                    sane = 1;
                    if (exact_out && tier == PK_VK_TIER_2_Q8_DOT4X8)
                        *exact_out = (bit_diffs == 0);
                }
            }
        }
        }
        free(hw); free(hw16); free(hws); free(haq); free(had); free(ha16); free(hout);

        /* Timed 4096x1024 T=256 benchmark (skipped when `sanity_only` is set) */
        if (sane && sanity_only) {
            gmac = 1.0;
        } else if (sane) {
            size_t wsz = (size_t)R * K * (is_fp16 ? 2u : 1u);
            void *zeros = calloc(1, wsz);
            /* On a discrete device an upload uses the same command buffer
             * as the timing loop. A failed wait can leave it in flight. */
            int up = zeros
              && pk_vk_buf_upload(c, &ba, zeros, (VkDeviceSize)T * K * (is_fp16 ? 2u : 1u), 0) == 0
              && pk_vk_buf_upload(c, &bw, zeros, (VkDeviceSize)wsz, 0) == 0
              && pk_vk_buf_upload(c, &bf, zeros, (VkDeviceSize)R * 4u, 0) == 0
              && (is_fp16 || pk_vk_buf_upload(c, &bad, zeros, (VkDeviceSize)T * (K / 32u) * 4u, 0) == 0);
            free(zeros);

            pk_vk_pc_gemm pc = { R, K, T, R, 0, 0, 0, 0 };
            const pk_vk_grid grid = t2_wmma
                ? (pk_vk_grid){ (R + 127u) / 128u, (T + 127u) / 128u }
                : pk_vk_gemm_grid(&pipe, R, T);
            double best = 1e30;
            int reps = 1;
            double p_start = pk_os_now();
            /* Run >= 6 rounds and >= 45 ms so cold-clocked GPUs (GB10, Iris Xe GuC,
             * AMD RDNA GFXOFF/P-states) reach steady boost clocks; very slow GPUs
             * (>50 ms) exit early. */
            for (int r = 0; up && r < 24; r++) {
                pk_lock_take(c->q_lock);
                c->vkResetCommandBuffer(c->xfer_cmd, 0);
                VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                                VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL };
                c->vkBeginCommandBuffer(c->xfer_cmd, &bi);
                c->vkCmdBindPipeline(c->xfer_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe);
                c->vkCmdBindDescriptorSets(c->xfer_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pl, 0, 1, &ds, 0, NULL);
                c->vkCmdPushConstants(c->xfer_cmd, pipe.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
                for (int k = 0; k < reps; k++)
                    c->vkCmdDispatch(c->xfer_cmd, grid.x, grid.y, 1);
                c->vkEndCommandBuffer(c->xfer_cmd);
                double t0 = pk_os_now();
                VkResult vr = pk_vk_submit_locked(c, c->xfer_cmd, c->xfer_fen);
                double dt = (pk_os_now() - t0) / (double)reps;
                pk_lock_give(c->q_lock);
                if (vr != VK_SUCCESS) { best = 1e30; break; }
                if (r == 0) {
                    if (dt < 0.0005) reps = 24;
                    else if (dt < 0.002) reps = 10;
                    else if (dt < 0.008) reps = 4;
                    else if (dt < 0.020) reps = 2;
                    else reps = 1;
                } else {
                    if (dt < best) best = dt;
                    if (r >= 2 && dt > 0.050) break;
                    if (r >= 6 && (pk_os_now() - p_start) >= 0.045) break;
                }
            }
            if (best < 1e20 && best > 1e-9)
                gmac = ((double)R * K * T * 1e-9) / best;
        }
    }

    if (dp && !c->lost) c->vkDestroyDescriptorPool(c->dev, dp, NULL);
    pk_vk_buf_free(c, &bw);
    pk_vk_buf_free(c, &bf);
    pk_vk_buf_free(c, &ba);
    pk_vk_buf_free(c, &bad);
    pk_vk_buf_free(c, &bo);
    pk_vk_pipe_free(c, &pipe);
    return gmac;
}

static const char *tier_label(int tier, int exact_t2, int use_t2_wmma) {
    if (tier == PK_VK_TIER_1_W8A16) return "tier1-w8a16 (coop_matrix)";
    if (tier == PK_VK_TIER_2_Q8_DOT4X8) {
        if (use_t2_wmma == 2)
            return exact_t2 ? "tier2-q8 (xmx, exact)" : "tier2-q8 (xmx)";
        if (use_t2_wmma == 1)
            return exact_t2 ? "tier2-q8 (wmma, exact)" : "tier2-q8 (wmma)";
        return exact_t2 ? "tier2-q8 (dot4x8, exact)" : "tier2-q8 (dot4x8)";
    }
    if (tier == PK_VK_TIER_3_W8A16) return "tier3-w8a16 (fp16)";
    return "";
}

/* ------------------------------------------- singleton probe & lifecycle --- */

static int              g_probed = 0;
static int              g_listed = 0;   /* list_devices_locked has run */
static VkPhysicalDevice g_pds[16];      /* the GPUs it found, software renderers left out */
static uint32_t         g_nd = 0;
/* The context models open on: the first, or the one a lost device's
 * successor was opened in (reopen_locked). A lost context is never freed
 * or written again, since the encoders opened on it still point at it. */
static pk_vk_ctx        g_ctx0;
static pk_vk_ctx       *g_cur = &g_ctx0;
#define g_ctx (*g_cur)
static int              g_attempts = 0, g_reopens = 0;
static int              g_probe_lost = 0;   /* the probe itself lost the device: its answer stands */
static VkPhysicalDevice g_best_phys = NULL;
static int              g_best_tier = PK_VK_TIER_NONE;
static int              g_best_exact = 0;
static int              g_best_wmma = 0;
static uint32_t         g_small_uma_mb = 0;

/* PIQUITO_GPU_TIER=1|2|3 and PIQUITO_GPU_DEV=N pin the tier and the device
 * for a measurement (core/env.c holds what each takes) */
static int env_want_tier(void) {
    switch (pk_env_int("PIQUITO_GPU_TIER", 0)) {
    case 1: return PK_VK_TIER_1_W8A16;
    case 2: return PK_VK_TIER_2_Q8_DOT4X8;
    case 3: return PK_VK_TIER_3_W8A16;
    }
    return 0;
}

static int env_want_dev(void) { return pk_env_int("PIQUITO_GPU_DEV", -1); }

/* Unified-memory GPUs measured offline and verified against their host CPU in
 * gpu/CLIMB.md. Table entries skip the startup timing race (~2 ms sanity check
 * only) so known fast APUs and known slow iGPUs always get a deterministic
 * verdict regardless of transient load.
 *
 * Unlisted unified GPUs are NOT locked out: any modern iGPU with Vulkan 1.4+,
 * >= 1 GB dedicated UMA, and either hardware matrix cores (T1 coop_f16 or
 * exact T2 WMMA at >= 1.50x CPU) or exact scalar dot4x8 (at >= 2.80x CPU)
 * auto-adopts both diarizer and ASR on its own. Older Tier-3-only iGPUs and
 * known slow chips (Adreno X1/X2) still short-circuit in pk_vk_asr_never()
 * with zero timing overhead. */
typedef struct {
    uint32_t    vendor_id;
    const char *name_sub;
    int         flags;
    int         pref_tier;
    uint32_t    min_api;    /* 0 = any; else minimum Vulkan API (and >=1 GB UMA) for auto-adoption */
    double      ref_gmac;
    const char *climb_ref;
} pk_vk_unified_dev;

static const pk_vk_unified_dev k_unified_devs[] = {
    { 0x10deu, "GB10",    PK_VK_U_DIAR | PK_VK_U_ASR,                      PK_VK_TIER_1_W8A16,     0u, 14000.0,
      "gpu/CLIMB.md: DGX Spark GB10 (T1; diar 2.35x; ASR 1.12x 1m, 2.81x 87m)" },
    { 0x10deu, "N1X",     PK_VK_U_DIAR | PK_VK_U_ASR,                      PK_VK_TIER_1_W8A16,     0u, 14800.0,
      "gpu/CLIMB.md: RTX Spark N1X (T1; diar 2.87x; ASR 3.23x 1m)" },
    { 0x1002u, "GFX1151", PK_VK_U_DIAR | PK_VK_U_ASR | PK_VK_U_NEED_WMMA,  PK_VK_TIER_2_Q8_DOT4X8, 0u, 19500.0,
      "gpu/CLIMB.md: Strix Halo GFX1151 (T2 WMMA; Parakeet 1.9x, Cohere 2B 2.2x, Qwen 2.2-2.5x)" },
    { 0x1002u, "880M",    PK_VK_U_DIAR | PK_VK_U_ASR | PK_VK_U_NEED_WMMA,  PK_VK_TIER_2_Q8_DOT4X8, VK_MAKE_API_VERSION(0, 1, 4, 0), 3600.0,
      "gpu/CLIMB.md: Radeon 880M Win11 (T2 WMMA, Vk 1.4+, >=1 GB UMA; Parakeet 1.8-2.3x, Qwen 1.6-2.3x)" },
    { 0x1002u, "780M",    PK_VK_U_DIAR | PK_VK_U_ASR | PK_VK_U_NEED_WMMA,  PK_VK_TIER_2_Q8_DOT4X8, VK_MAKE_API_VERSION(0, 1, 4, 0), 2800.0,
      "gpu/CLIMB.md: Radeon 780M Win11 (T2 WMMA, Vk 1.4+, >=1 GB UMA; Parakeet 2.1x, Cohere 2.0x, Qwen 1.6-2.7x)" },
    { 0x1002u, "680M",    PK_VK_U_DIAR | PK_VK_U_ASR,                      PK_VK_TIER_2_Q8_DOT4X8, VK_MAKE_API_VERSION(0, 1, 4, 0), 2150.0,
      "gpu/CLIMB.md: Radeon 680M RDNA 2 (T2 dot4x8 exact, Vk 1.4+, >=1 GB UMA; Parakeet 2.5x, Cohere 2.2x, Qwen 1.8-2.8x)" },
    { 0x1002u, "RENOIR",  PK_VK_U_DIAR,                                    PK_VK_TIER_3_W8A16,     0u,   840.0,
      "gpu/CLIMB.md: Vega 8 RENOIR (T3; diar 1.29x; ASR CPU)" },
    /* Intel Iris Xe (Tiger/Alder/Raptor Lake, 80-96 EU): although Vulkan
     * startup time does not pay off for very short files, most files are long
     * enough where it matters (1.4-2.3x transcription speedup), so it was
     * decided to default to the GPU when Vulkan 1.4+ and >=1 GB UMA are
     * present. Table-listed so the choice stays deterministic rather than
     * flipping across the timed probe threshold (diarizer also gains 1.06-1.09x). */
    { 0x8086u, "Xe Graphics", PK_VK_U_DIAR | PK_VK_U_ASR,                  PK_VK_TIER_2_Q8_DOT4X8, VK_MAKE_API_VERSION(0, 1, 4, 0), 1500.0,
      "gpu/CLIMB.md: Iris Xe (T2 dot4x8 exact, Vk 1.4+, >=1 GB UMA; ASR 1.4-2.3x, diar 1.06-1.09x)" },
    /* Intel Arc 140V and 130V (Lunar Lake, Xe2, eight and seven Xe cores):
     * the timed race reads the 140V at only 1.4-1.7x its CPU, under the 2.80x
     * an unlisted exact dot4x8 iGPU needs, because a Lunar Lake CPU's short
     * burst outruns its sustained speed. On whole files the 140V ran Ultra
     * 2.6x, GigaAM 2.4x, nano 2.0x and the 2B 2.8x as fast as the CPU, the
     * same words but GigaAM's 7 of 2,178 (gpu/CLIMB.md, 2026-12-20). Its
     * driver offers XMX int8 matrices, and the race chose dot4x8 over them:
     * the XMX GEMM ran Ultra at 84x where dot4x8 ran 164x, so PK_VK_U_SCALAR
     * keeps the listed path off it. The 130V has seven of its eight Xe cores
     * beside a slower CPU of the same kind. */
    { 0x8086u, "140V",        PK_VK_U_DIAR | PK_VK_U_ASR | PK_VK_U_SCALAR, PK_VK_TIER_2_Q8_DOT4X8, VK_MAKE_API_VERSION(0, 1, 4, 0), 2300.0,
      "gpu/CLIMB.md: Arc 140V Lunar Lake (T2 dot4x8 exact, Vk 1.4+, >=1 GB UMA; ASR 2.0-2.8x)" },
    { 0x8086u, "130V",        PK_VK_U_DIAR | PK_VK_U_ASR | PK_VK_U_SCALAR, PK_VK_TIER_2_Q8_DOT4X8, VK_MAKE_API_VERSION(0, 1, 4, 0), 2000.0,
      "gpu/CLIMB.md: Arc 130V Lunar Lake (as the 140V, seven Xe cores)" },
    /* Snapdragon X1/X2 Adreno: inexact T2, 0.13x probe vs Oryon CPU, 2.5 s TDR;
     * listed so pk_vk_asr_never() skips the ~0.5 s startup probe. --gpu still works. */
    { 0x5143u, "X1-",     0,                                               PK_VK_TIER_2_Q8_DOT4X8, 0u,   251.0,
      "gpu/CLIMB.md: Adreno X1-85 (T2 inexact, 0.12x probe; stays on CPU, 2026-12-03)" },
    { 0x5143u, "X2-",     0,                                               PK_VK_TIER_2_Q8_DOT4X8, 0u,   386.0,
      "gpu/CLIMB.md: Adreno X2-85 (T2 inexact, 0.13x probe, 2.5 s TDR; stays on CPU, 2026-12-03)" },
};

static const char *gate_fail_hint(int gate_fail) {
    if (gate_fail == 3)
        return "update graphics driver (Vulkan 1.4+) and UEFI UMA (4 GB+) for auto GPU";
    if (gate_fail == 1)
        return "update graphics driver (Vulkan 1.4+) for auto GPU";
    if (gate_fail == 2)
        return "raise UEFI UMA to 4 GB+ for auto GPU";
    return NULL;
}

static const pk_vk_unified_dev *find_unified_dev(uint32_t vendor_id, const char *device_name) {
    for (size_t i = 0; i < sizeof k_unified_devs / sizeof k_unified_devs[0]; i++) {
        if (k_unified_devs[i].vendor_id == vendor_id
            && strstr(device_name, k_unified_devs[i].name_sub) != NULL)
            return &k_unified_devs[i];
    }
    return NULL;
}

/* The probe's first half: the loader, an instance and the GPUs it lists,
 * with nothing timed and no device opened. Where there is none the probe is
 * over, g_probed with the reason; else g_pds holds them for its second
 * half (run_probe_locked), or for a question the list alone answers
 * (pk_vk_asr_never). */
static void list_devices_locked(void) {
    if (g_listed) return;
    g_listed = 1;
    g_probed = 1;       /* a return below is the probe's answer: no GPU, and why */
    memset(&g_ctx, 0, sizeof g_ctx);

    pk_gpu_info *info = &g_ctx.info;
    info->status = PK_GPU_NONE;

    g_ctx.lib = dl_open_vulkan();
    if (!g_ctx.lib) {
#ifdef _WIN32
        snprintf(info->reason, sizeof info->reason, "vulkan-1.dll not found");
#else
        snprintf(info->reason, sizeof info->reason, "libvulkan.so.1 not found");
#endif
        return;
    }

    void *sym = dl_sym(g_ctx.lib, "vkGetInstanceProcAddr");
    if (!sym) {
        snprintf(info->reason, sizeof info->reason, "vkGetInstanceProcAddr missing");
        dl_close(g_ctx.lib); g_ctx.lib = NULL;
        return;
    }
    memcpy(&g_ctx.vkGetInstanceProcAddr, &sym, sizeof sym);

    PFN_vkVoidFunction p_ci = g_ctx.vkGetInstanceProcAddr(NULL, "vkCreateInstance");
    if (!p_ci) {
        snprintf(info->reason, sizeof info->reason, "vkCreateInstance missing");
        dl_close(g_ctx.lib); g_ctx.lib = NULL;
        return;
    }
    memcpy(&g_ctx.vkCreateInstance, &p_ci, sizeof p_ci);

    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "libpiquito";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkResult vr = g_ctx.vkCreateInstance(&ici, NULL, &g_ctx.inst);
    if (vr != VK_SUCCESS) {
        app.apiVersion = VK_MAKE_API_VERSION(0, 1, 2, 0);
        vr = g_ctx.vkCreateInstance(&ici, NULL, &g_ctx.inst);
    }
    g_ctx.inst_api = app.apiVersion;
    if (vr != VK_SUCCESS) {
        snprintf(info->reason, sizeof info->reason, "no Vulkan driver (vkCreateInstance=%d)", (int)vr);
        dl_close(g_ctx.lib); g_ctx.lib = NULL;
        return;
    }
    if (load_instance_procs(&g_ctx) != 0) {
        if (g_ctx.vkDestroyInstance) g_ctx.vkDestroyInstance(g_ctx.inst, NULL);
        g_ctx.inst = NULL;
        dl_close(g_ctx.lib); g_ctx.lib = NULL;
        snprintf(info->reason, sizeof info->reason, "incomplete Vulkan 1.2 loader");
        return;
    }

    /* Ask for the handles directly. Counting first cost another
     * 1.1 s on the RTX Spark (gpu/CLIMB.md, 2026-12-12). On
     * VK_INCOMPLETE, nd still says how many the driver wrote.
     * As before, ignore devices past the first 16. */
    uint32_t nd = (uint32_t)(sizeof g_pds / sizeof g_pds[0]);
    VkPhysicalDevice *pds = g_pds;
    vr = g_ctx.vkEnumeratePhysicalDevices(g_ctx.inst, &nd, pds);
    if ((vr != VK_SUCCESS && vr != VK_INCOMPLETE) || nd == 0) {
        g_ctx.vkDestroyInstance(g_ctx.inst, NULL); g_ctx.inst = NULL;
        dl_close(g_ctx.lib); g_ctx.lib = NULL;
        snprintf(info->reason, sizeof info->reason, "no Vulkan physical devices");
        return;
    }

    /* Filter out software renderers (e.g. Mesa llvmpipe) up front so single-GPU
     * Linux systems keep the winning logical device open instead of destroying
     * and recreating it (~170-220 ms saved on NVIDIA Linux drivers). */
    uint32_t ngpu = 0;
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties p10;
        memset(&p10, 0, sizeof p10);
        g_ctx.vkGetPhysicalDeviceProperties(pds[i], &p10);
        if (p10.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU)
            pds[ngpu++] = pds[i];
    }
    nd = ngpu;
    if (nd == 0) {
        g_ctx.vkDestroyInstance(g_ctx.inst, NULL); g_ctx.inst = NULL;
        dl_close(g_ctx.lib); g_ctx.lib = NULL;
        snprintf(info->reason, sizeof info->reason, "no compatible Vulkan compute GPU");
        return;
    }
    g_nd = nd;
    g_probed = 0;
}

static void run_probe_locked(void) {
    if (g_probed) return;
    list_devices_locked();
    if (g_probed) return;
    g_probed = 1;

    pk_gpu_info *info = &g_ctx.info;
    VkPhysicalDevice *pds = g_pds;
    const uint32_t nd = g_nd;
    int want_dev  = env_want_dev();
    int want_tier = env_want_tier();

    double   cpu_gmac = 0.0;
    double   best_gmac = 0.0;
    int      best_idx  = -1;
    int      best_tier = PK_VK_TIER_NONE;
    int      best_exact = 0;
    int      best_wmma = 0;
    int      best_unified = 0;
    int      best_uflags = 0;
    int      best_verified = 0;
    int      best_gate_fail = 0; /* bit0: old Vulkan API (< min_api), bit1: small UMA */
    uint32_t best_api = 0;
    uint32_t best_small_uma = 0;
    char     best_name[128] = "";
    char     best_drv[64]   = "";

    for (uint32_t i = 0; i < nd; i++) {
        if (want_dev >= 0 && (int)i != want_dev) continue;
        if (open_physical_device(&g_ctx, pds[i]) != 0) continue;

        VkPhysicalDeviceProperties p10;
        g_ctx.vkGetPhysicalDeviceProperties(pds[i], &p10);
        const pk_vk_unified_dev *ud = g_ctx.is_unified ? find_unified_dev(p10.vendorID, p10.deviceName) : NULL;

        int    pick_t = PK_VK_TIER_NONE;
        double pick_g = 0.0;
        int    pick_ex = 0;
        int    pick_wmma = 0;
        int    pick_ver = 0;

        /* Fast path for table-verified unified GPUs: run only the mathematical
         * correctness sanity check (~2 ms) on the verified tier. */
        if (!want_tier && ud && ud->pref_tier) {
            int ex = 0;
            if (probe_tier(&g_ctx, ud->pref_tier, 0, &ex, 1) > 0.0) {
                pick_t = ud->pref_tier;
                pick_g = ud->ref_gmac;
                pick_ex = (ud->pref_tier == PK_VK_TIER_2_Q8_DOT4X8) ? ex : 0;
                if (ud->flags & PK_VK_U_SCALAR) {
                    /* dot4x8 as timed: no matrix GEMM (k_unified_devs) */
                } else if (ud->pref_tier == PK_VK_TIER_2_Q8_DOT4X8 && g_ctx.has_coop_i8) {
                    int ex_w = 0;
                    if (probe_tier(&g_ctx, PK_VK_TIER_2_Q8_DOT4X8, 1, &ex_w, 1) > 0.0 && ex_w) {
                        pick_wmma = 1;
                        pick_ex = ex && ex_w;
                    }
                } else if (ud->pref_tier == PK_VK_TIER_2_Q8_DOT4X8 && g_ctx.has_xmx_i8) {
                    int ex_w = 0;
                    if (probe_tier(&g_ctx, PK_VK_TIER_2_Q8_DOT4X8, 2, &ex_w, 1) > 0.0 && ex_w) {
                        pick_wmma = 2;
                        pick_ex = ex && ex_w;
                    }
                }
                pick_ver = 1;
            }
        }

        if (pick_t == PK_VK_TIER_NONE) {
            if (cpu_gmac <= 0.0)
                cpu_gmac = pk_gpu_cpu_gmac();
            double g1 = 0.0, g2 = 0.0, g2w = 0.0, g3 = 0.0;
            int ex2 = 0, ex2w = 0, use_w = 0;
            if (!want_tier || want_tier == PK_VK_TIER_1_W8A16)
                g1 = probe_tier(&g_ctx, PK_VK_TIER_1_W8A16, 0, NULL, 0);
            if (!want_tier || want_tier == PK_VK_TIER_2_Q8_DOT4X8) {
                g2 = probe_tier(&g_ctx, PK_VK_TIER_2_Q8_DOT4X8, 0, &ex2, 0);
                if (g_ctx.has_coop_i8) {
                    g2w = probe_tier(&g_ctx, PK_VK_TIER_2_Q8_DOT4X8, 1, &ex2w, 0);
                    if (g2w > g2 && ex2w) {
                        g2 = g2w;
                        ex2 = ex2 && ex2w;
                        use_w = 1;
                    }
                }
                if (g_ctx.has_xmx_i8) {
                    int ex2x = 0;
                    double g2x = probe_tier(&g_ctx, PK_VK_TIER_2_Q8_DOT4X8, 2, &ex2x, 0);
                    if (g2x > g2 && ex2x) {
                        g2 = g2x;
                        ex2 = ex2 && ex2x;
                        use_w = 2;
                    }
                }
            }
            if (want_tier == PK_VK_TIER_3_W8A16 || (!want_tier && g1 <= 0.0 && g2 <= 0.0))
                g3 = probe_tier(&g_ctx, PK_VK_TIER_3_W8A16, 0, NULL, 0);

            /* Pick Tier 1 whenever it is within 85% of Tier 2: NVIDIA Tensor Cores
             * measure 1.0-2.5x of Tier 2 and run faster end-to-end (B=4), whereas
             * AMD RDNA 3/3.5 measures ~0.27-0.53x of Tier 2. The 0.85x deadband
             * prevents clock jitter on unified Blackwell (GB10) from flipping tiers. */
            if (g1 > 0.0 && (g2 <= 0.0 || g1 >= g2 * 0.85)) {
                pick_t = PK_VK_TIER_1_W8A16; pick_g = g1; pick_ex = 0; pick_wmma = 0;
            } else if (g2 > 0.0) {
                pick_t = PK_VK_TIER_2_Q8_DOT4X8; pick_g = g2; pick_ex = ex2; pick_wmma = use_w;
            } else if (g3 > 0.0) {
                pick_t = PK_VK_TIER_3_W8A16; pick_g = g3; pick_ex = 0; pick_wmma = 0;
            }
        }

        if (pick_g > best_gmac) {
            best_gmac = pick_g;
            best_idx  = (int)i;
            best_tier = pick_t;
            best_exact = pick_ex;
            best_wmma = pick_wmma;
            best_unified = g_ctx.is_unified;
            best_uflags = g_ctx.is_unified ? (ud && pick_ver ? ud->flags : 0) : (PK_VK_U_DIAR | PK_VK_U_ASR);
            best_gate_fail = 0;
            if (g_ctx.is_unified && ud && pick_ver) {
                if ((ud->flags & PK_VK_U_NEED_WMMA) && !pick_wmma)
                    best_uflags &= ~PK_VK_U_ASR;
                if (ud->min_api && p10.apiVersion < ud->min_api)
                    best_gate_fail |= 1;
                if (ud->min_api && g_ctx.small_uma_mb > 0)
                    best_gate_fail |= 2;
                if (best_gate_fail)
                    best_uflags = 0;
            }
            best_verified = pick_ver;
            best_api = p10.apiVersion;
            best_small_uma = g_ctx.small_uma_mb;
            snprintf(best_name, sizeof best_name, "%.127s", p10.deviceName);
            snprintf(best_drv, sizeof best_drv, "Vulkan %u.%u.%u (%s)",
                     VK_API_VERSION_MAJOR(p10.apiVersion),
                     VK_API_VERSION_MINOR(p10.apiVersion),
                     VK_API_VERSION_PATCH(p10.apiVersion),
                     g_ctx.is_unified ? "unified" : "discrete");
        }
        if (g_ctx.lost) {
            /* a timing submission failed (pk_vk_submit_locked): the device is
             * left as it is and no model is given it, or one opened in its
             * place, which no timing has chosen */
            g_probe_lost = 1;
            info->status = PK_GPU_REJECTED;
            snprintf(info->device, sizeof info->device, "%.127s", p10.deviceName);
            snprintf(info->reason, sizeof info->reason, "it did not finish a submission");
            return;
        }
        /* Keep the winning device open on the last iteration to avoid redundant
         * destroy + recreate on single-GPU machines. */
        if (i + 1u < nd || (int)i != best_idx)
            destroy_device_only(&g_ctx);
    }

    if (best_idx < 0 || best_tier == PK_VK_TIER_NONE) {
        destroy_device_only(&g_ctx);
        g_ctx.vkDestroyInstance(g_ctx.inst, NULL); g_ctx.inst = NULL;
        dl_close(g_ctx.lib); g_ctx.lib = NULL;
        snprintf(info->reason, sizeof info->reason, "no compatible Vulkan compute GPU");
        return;
    }

    g_best_phys     = pds[best_idx];
    g_best_tier     = best_tier;
    g_best_exact    = best_exact;
    g_best_wmma     = best_wmma;
    g_small_uma_mb  = best_small_uma;
    g_ctx.pinned_tier = want_tier;

    snprintf(info->api,    sizeof info->api,    "vulkan");
    snprintf(info->device, sizeof info->device, "%s", best_name);
    snprintf(info->driver, sizeof info->driver, "%s", best_drv);
    snprintf(info->tier,   sizeof info->tier,   "%s", tier_label(best_tier, best_exact, best_wmma));
    info->gpu_gmac = best_gmac;
    info->cpu_gmac = cpu_gmac;
    info->exact    = best_exact;

    double ratio = cpu_gmac > 0.0 ? best_gmac / cpu_gmac : 0.0;
    if (best_unified && !best_verified) {
        int has_mat = (best_tier == PK_VK_TIER_1_W8A16)
                   || (best_tier == PK_VK_TIER_2_Q8_DOT4X8 && best_wmma && best_exact);
        int has_sc  = (best_tier == PK_VK_TIER_2_Q8_DOT4X8 && !best_wmma && best_exact);
        int gf = 0;
        if (has_mat || has_sc) {
            if (best_api < VK_MAKE_API_VERSION(0, 1, 4, 0)) gf |= 1;
            if (best_small_uma > 0) gf |= 2;
        }
        best_gate_fail = (has_mat || ratio >= PK_VK_ADOPT_RATIO_UNIFIED_ASR_SCALAR) ? gf : 0;
        if (ratio >= PK_VK_ADOPT_RATIO_UNIFIED_DIAR)
            best_uflags |= PK_VK_U_DIAR;
        if (!gf) {
            if (has_mat && ratio >= PK_VK_ADOPT_RATIO_UNIFIED_ASR_MAT)
                best_uflags |= PK_VK_U_DIAR | PK_VK_U_ASR;
            else if (has_sc && ratio >= PK_VK_ADOPT_RATIO_UNIFIED_ASR_SCALAR)
                best_uflags |= PK_VK_U_DIAR | PK_VK_U_ASR;
        }
    }
    double adopt_floor = !best_unified ? PK_VK_ADOPT_RATIO_DISCRETE : PK_VK_ADOPT_RATIO_UNIFIED_DIAR;
    int adopt = (best_verified && best_uflags != 0) || ratio >= adopt_floor || want_tier != 0;
    if (adopt && (g_ctx.dev || open_physical_device(&g_ctx, pds[best_idx]) == 0)) {
        g_ctx.tier = best_tier;
        g_ctx.exact_t2 = best_exact;
        g_ctx.use_t2_wmma = best_wmma;
        g_ctx.pinned_tier = want_tier;
        g_ctx.unified_flags = best_uflags;
        info->status = PK_GPU_ACTIVE;
        /* what an auto run puts here: the diarizer always, Parakeet as
         * pk_vk_asr_open decides it (gpu/vk_parakeet.c) */
        info->diar = 1;
        info->asr  = !best_unified || (best_uflags & PK_VK_U_ASR) || want_tier != 0;
        if (best_verified) {
            if (best_uflags & PK_VK_U_ASR)
                snprintf(info->reason, sizeof info->reason, "verified unified GPU");
            else
                snprintf(info->reason, sizeof info->reason,
                         "verified unified GPU; diarizer auto, ASR CPU");
        } else if (!best_unified || (best_uflags & PK_VK_U_ASR) || want_tier != 0) {
            snprintf(info->reason, sizeof info->reason,
                     "GPU %.0f vs CPU %.0f GMAC/s (%.1fx)", best_gmac, cpu_gmac, ratio);
        } else {
            snprintf(info->reason, sizeof info->reason,
                     "GPU %.0f vs CPU %.0f GMAC/s (%.1fx; diarizer auto, ASR CPU)",
                     best_gmac, cpu_gmac, ratio);
        }
    } else {
        destroy_device_only(&g_ctx);
        g_ctx.unified_flags = 0;
        info->status = PK_GPU_REJECTED;
        const char *hint = gate_fail_hint(best_gate_fail);
        if (best_verified) {        /* listed for neither the diarizer nor Parakeet: no timing was run */
            snprintf(info->reason, sizeof info->reason, "%s",
                     hint ? hint : "measured no faster than the CPU");
        } else if (hint) {
            snprintf(info->reason, sizeof info->reason,
                     "GPU %.0f vs CPU %.0f GMAC/s (%.2fx < %.2fx; %s)",
                     best_gmac, cpu_gmac, ratio, adopt_floor, hint);
        } else {
            snprintf(info->reason, sizeof info->reason,
                     "GPU %.0f vs CPU %.0f GMAC/s (%.2fx < %.2fx)",
                     best_gmac, cpu_gmac, ratio, adopt_floor);
        }
    }
}

/* Whether the list of GPUs alone says a transcriber left to choose stays
 * on the CPU: 1, with the reason in *out, where every GPU here shares the
 * CPU's memory and cannot pass the ASR auto-adoption gates (table entry with
 * no PK_VK_U_ASR, legacy Tier-3-only iGPU without dot4x8/coop_f16, or a
 * modern iGPU blocked by Vulkan < 1.4 or <= 512 MB UEFI UMA). Unlisted modern
 * unified GPUs (Vulkan 1.4+, >= 1 GB UMA, dot4x8 or coop_f16) return 0 so
 * run_probe_locked() times them against the CPU. */
int pk_vk_asr_never(pk_gpu_info *out) {
    vk_lock();
    if (!g_probed) list_devices_locked();
    int never = 0;
    if (!g_probed && !env_want_tier()) {
        const int want_dev = env_want_dev();
        VkPhysicalDeviceProperties first;
        memset(&first, 0, sizeof first);
        int n = 0, gate_fail = 0, first_kind = 0;
        never = 1;
        for (uint32_t i = 0; i < g_nd && never; i++) {
            if (want_dev >= 0 && (int)i != want_dev) continue;
            VkPhysicalDeviceProperties p10;
            VkPhysicalDeviceMemoryProperties mp;
            memset(&p10, 0, sizeof p10);
            memset(&mp, 0, sizeof mp);
            g_ctx.vkGetPhysicalDeviceProperties(g_pds[i], &p10);
            g_ctx.vkGetPhysicalDeviceMemoryProperties(g_pds[i], &mp);
            uint32_t dev_mt, host_mt;
            int unified = mem_types(&mp, p10.deviceType, &dev_mt, &host_mt);
            if (!unified) {
                never = 0;
                break;
            }
            const pk_vk_unified_dev *ud = find_unified_dev(p10.vendorID, p10.deviceName);
            int gf = 0, kind = 0; /* 0: listed no-ASR, 1: listed diar-only, 2: legacy T3-only */
            if (ud) {
                if (ud->min_api) {
                    if (p10.apiVersion < ud->min_api) gf |= 1;
                    if (detect_small_uma_mb(&mp, p10.deviceType, dev_mt) > 0) gf |= 2;
                }
                if ((ud->flags & PK_VK_U_ASR) && !gf) {
                    never = 0;
                    break;
                }
                if (!gf && (ud->flags & PK_VK_U_DIAR))
                    kind = 1;
            } else {
                pk_vk_phys_caps cap;
                query_phys_caps(&g_ctx, g_pds[i], &cap);
                if (!cap.viable)
                    continue;
                if (cap.has_dot || cap.has_coop_f16 || cap.has_coop_i8 || cap.has_xmx_i8) {
                    if (p10.apiVersion < VK_MAKE_API_VERSION(0, 1, 4, 0)) gf |= 1;
                    if (cap.small_uma_mb > 0) gf |= 2;
                    if (!gf) {
                        never = 0;
                        break;
                    }
                } else {
                    kind = 2;
                }
            }
            if (!n++) {
                first = p10;
                gate_fail = gf;
                first_kind = kind;
            }
        }
        if (!n) never = 0;
        if (never && out) {
            memset(out, 0, sizeof *out);
            out->status = PK_GPU_REJECTED;
            snprintf(out->api, sizeof out->api, "vulkan");
            snprintf(out->device, sizeof out->device, "%.127s", first.deviceName);
            snprintf(out->driver, sizeof out->driver, "Vulkan %u.%u.%u (unified)",
                     VK_API_VERSION_MAJOR(first.apiVersion), VK_API_VERSION_MINOR(first.apiVersion),
                     VK_API_VERSION_PATCH(first.apiVersion));
            const char *hint = gate_fail_hint(gate_fail);
            if (hint)
                snprintf(out->reason, sizeof out->reason, "%s", hint);
            else if (first_kind == 1)
                snprintf(out->reason, sizeof out->reason, "verified unified GPU; diarizer auto, ASR CPU");
            else if (first_kind == 2)
                snprintf(out->reason, sizeof out->reason, "unified GPU lacks int8 dot/matrix compute");
            else
                snprintf(out->reason, sizeof out->reason, "measured no faster than the CPU");
        }
    }
    vk_unlock();
    return never;
}

/* A probe describes the current context. An encoder can still point to
 * an earlier one. Keep each context's original settings for its successor. */
int pk_vk_context_info(const pk_vk_ctx *c, const pk_gpu_info *info, pk_gpu_info *out) {
    const int lost = c->lost;
    if (out) {
        *out = *info;
        if (lost) {
            out->status = PK_GPU_REJECTED;
            out->asr = out->diar = 0;
            snprintf(out->reason, sizeof out->reason, "it did not finish a submission");
        }
    }
    return !lost;
}

void pk_vk_probe(pk_gpu_info *out) {
    vk_lock();
    run_probe_locked();
    pk_vk_context_info(&g_ctx, &g_ctx.info, out);
    vk_unlock();
}

size_t pk_vk_note(char *buf, size_t cap) {
    if (!buf || !cap) return 0;
    buf[0] = '\0';
    vk_lock();
    uint32_t mb = g_probed ? g_small_uma_mb : 0u;
    vk_unlock();
    if (!mb) return 0;
    int n = snprintf(buf, cap,
                     "dedicated UMA VRAM is %u MB (using shared GART memory; "
                     "raising UEFI UMA to 4 GB+ improves GPU speed)",
                     (unsigned)mb);
    return n > 0 ? (size_t)n : 0;
}

/* A new device where the last was lost, for the next model that opens. A
 * program that stays up (the app, a server) would otherwise run on the CPU
 * from one reset by Windows until it was restarted. The lost context
 * stays as it is, with everything its device held (above, "A device that
 * is lost"), and a new one takes its place: the same loader, instance and
 * physical device, and the tier the probe chose, with a device, queue and
 * pipelines of its own. Weights are uploaded again, since a model's cache
 * is its context's (vk_cohere.c, get_co_model).
 *
 * PK_VK_REOPENS times a process: a GPU that is lost again and again ends
 * on the CPU, and what each lost device held is not known to be given
 * back before the process ends. Returns 1 with g_cur the new context. */
#define PK_VK_REOPENS 3
static int reopen_locked(void) {
    pk_vk_ctx *old = g_cur;
    if (g_probe_lost || g_attempts >= PK_VK_REOPENS || !old->inst || !old->phys)
        return 0;
    g_attempts++;
    pk_vk_ctx *n = malloc(sizeof *n);
    if (!n)
        return 0;
    memcpy(n, old, sizeof *n);
    n->lost = 0;
    n->dev = NULL;
    n->queue = NULL;
    n->q_lock = NULL;
    n->xfer_pool = 0;
    n->xfer_cmd = NULL;
    n->xfer_fen = 0;
    n->done_seq = 0;
    memset(&n->done_src, 0, sizeof n->done_src);
    memset(&n->done_dst, 0, sizeof n->done_dst);
    memset(&n->pipes, 0, sizeof n->pipes);
    if (open_physical_device(n, old->phys) != 0) {
        free(n);
        return 0;
    }
    g_cur = n;
    g_reopens++;
    return 1;
}

pk_vk_ctx *pk_vk_acquire(int mode, pk_gpu_info *info_out) {
    vk_lock();
    run_probe_locked();
    pk_vk_ctx *ret = NULL;
    const int wanted = mode == PK_GPU_MODE_FORCE || (mode == PK_GPU_MODE_AUTO && g_ctx.info.status == PK_GPU_ACTIVE);
    const int lost = g_ctx.lost && (!wanted || !reopen_locked());
    if (lost) {
        /* This open has no usable device. */
    } else if (mode == PK_GPU_MODE_AUTO) {
        if (g_ctx.info.status == PK_GPU_ACTIVE && g_ctx.dev)
            ret = &g_ctx;
    } else if (mode == PK_GPU_MODE_FORCE) {
        if (g_ctx.dev) {
            ret = &g_ctx;
        } else if (g_ctx.inst && g_best_phys
                   && open_physical_device(&g_ctx, g_best_phys) == 0) {
            g_ctx.tier = g_best_tier;
            g_ctx.exact_t2 = g_best_exact;
            g_ctx.use_t2_wmma = g_best_wmma;
            g_ctx.pinned_tier = env_want_tier();
            ret = &g_ctx;
        }
    }
    if (info_out) {
        if (!pk_vk_context_info(&g_ctx, &g_ctx.info, info_out))
            ret = NULL;
        if (lost && !g_probe_lost) {
            snprintf(info_out->reason, sizeof info_out->reason, "it stopped answering %d time%s in this run",
                     g_reopens + 1, g_reopens ? "s" : "");
        } else if (ret && info_out->status == PK_GPU_REJECTED) {
            info_out->status = PK_GPU_ACTIVE;
            if (info_out->cpu_gmac > 0.0)
                snprintf(info_out->reason, sizeof info_out->reason,
                         "forced (--gpu): GPU %.0f vs CPU %.0f GMAC/s",
                         info_out->gpu_gmac, info_out->cpu_gmac);
            else                    /* a listed GPU: its timing was never run */
                snprintf(info_out->reason, sizeof info_out->reason, "forced (--gpu)");
        }
    }
    vk_unlock();
    return ret;
}

void pk_vk_model_release(const pk_model *m) {
    pk_vk_parakeet_release(m);
    pk_vk_diar_release(m);
    pk_vk_cohere_release(m);
    pk_vk_qwen_release(m);
    pk_vk_gigaam_release(m);
}
