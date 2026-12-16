/* Minimal Vulkan 1.3 + VK_KHR_cooperative_matrix C11 ABI definitions.
 *
 * Keeps libpiquito free of build-time Vulkan SDK / libvulkan-dev dependencies:
 * every symbol is resolved lazily at run time through dlopen("libvulkan.so.1")
 * or LoadLibraryExW of System32's vulkan-1.dll. Struct layouts match Khronos vulkan_core.h
 * on 64-bit LP64 (Linux) and LLP64 (Windows). Internal to gpu/. */
#ifndef PK_VK_MIN_H
#define PK_VK_MIN_H

#include <stddef.h>
#include <stdint.h>

/* The pads below stand for Khronos's fields at their 64-bit offsets; on a
 * 32-bit target 14 to 25 of the layouts differ (checked against
 * vulkan_core.h 371 on 13 targets, gpu/CLIMB.md, 2026-12-12). */
_Static_assert(sizeof(void *) == 8, "gpu/vk_min.h's struct layouts are Khronos's on 64-bit targets only");

#if defined(_WIN32) && !defined(_WIN64)
#define VKAPI_ATTR
#define VKAPI_CALL __stdcall
#else
#define VKAPI_ATTR
#define VKAPI_CALL
#endif
#define VKAPI_PTR VKAPI_CALL

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t  VkResult;

#define VK_TRUE  1u
#define VK_FALSE 0u
#define VK_SUCCESS 0
#define VK_INCOMPLETE 5
#define VK_ERROR_OUT_OF_HOST_MEMORY   (-1)
#define VK_ERROR_OUT_OF_DEVICE_MEMORY (-2)
#define VK_ERROR_DEVICE_LOST          (-4)
#define VK_ERROR_INCOMPATIBLE_DRIVER  (-9)
#define VK_WHOLE_SIZE (~(uint64_t)0)
#define VK_MAKE_API_VERSION(v, maj, min, pat) \
    ((((uint32_t)(v)) << 29) | (((uint32_t)(maj)) << 22) | (((uint32_t)(min)) << 12) | ((uint32_t)(pat)))
#define VK_API_VERSION_MAJOR(v) (((uint32_t)(v) >> 22) & 0x7fu)
#define VK_API_VERSION_MINOR(v) (((uint32_t)(v) >> 12) & 0x3ffu)
#define VK_API_VERSION_PATCH(v) ((uint32_t)(v) & 0xfffu)
#define VK_API_VERSION_1_3 VK_MAKE_API_VERSION(0, 1, 3, 0)

#define VK_MAX_PHYSICAL_DEVICE_NAME_SIZE 256
#define VK_UUID_SIZE 16
#define VK_MAX_EXTENSION_NAME_SIZE 256
#define VK_MAX_MEMORY_TYPES 32
#define VK_MAX_MEMORY_HEAPS 16

typedef struct VkInstance_T       *VkInstance;
typedef struct VkPhysicalDevice_T *VkPhysicalDevice;
typedef struct VkDevice_T         *VkDevice;
typedef struct VkQueue_T          *VkQueue;
typedef struct VkCommandBuffer_T  *VkCommandBuffer;

typedef uint64_t VkDeviceMemory;
typedef uint64_t VkBuffer;
typedef uint64_t VkFence;
typedef uint64_t VkShaderModule;
typedef uint64_t VkPipelineCache;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipeline;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkCommandPool;

/* Structure types (VkStructureType) */
enum {
    VK_STRUCTURE_TYPE_APPLICATION_INFO                                       = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO                                   = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO                               = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO                                     = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO                                            = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO                                   = 5,
    VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE                                    = 6,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO                                      = 8,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO                                     = 12,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO                              = 16,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO                      = 18,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO                           = 29,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO                            = 30,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO                      = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO                            = 33,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO                           = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET                                   = 35,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO                               = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO                           = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO                              = 42,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER                                         = 46,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES                    = 49,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES                  = 50,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES                    = 51,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES                    = 53,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES                  = 54,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2                             = 1000059000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2                           = 1000059001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2                    = 1000059006,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO = 1000225001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT           = 1000237000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR        = 1000506000,
    VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR                      = 1000506001
};

/* Physical device types */
enum {
    VK_PHYSICAL_DEVICE_TYPE_OTHER          = 0,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU   = 2,
    VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU    = 3,
    VK_PHYSICAL_DEVICE_TYPE_CPU            = 4
};

/* Cooperative matrix component types & scopes */
enum {
    VK_COMPONENT_TYPE_FLOAT16_KHR = 0,
    VK_COMPONENT_TYPE_FLOAT32_KHR = 1,
    VK_COMPONENT_TYPE_FLOAT64_KHR = 2,
    VK_COMPONENT_TYPE_SINT8_KHR   = 3,
    VK_COMPONENT_TYPE_SINT16_KHR  = 4,
    VK_COMPONENT_TYPE_SINT32_KHR  = 5,
    VK_SCOPE_SUBGROUP_KHR         = 3
};

/* Flags & enums */
enum {
    VK_QUEUE_GRAPHICS_BIT                                    = 0x00000001u,
    VK_QUEUE_COMPUTE_BIT                                     = 0x00000002u,
    VK_QUEUE_TRANSFER_BIT                                    = 0x00000004u,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT                      = 0x00000001u,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT                      = 0x00000002u,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT                     = 0x00000004u,
    VK_MEMORY_PROPERTY_HOST_CACHED_BIT                       = 0x00000008u,
    VK_MEMORY_HEAP_DEVICE_LOCAL_BIT                          = 0x00000001u,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT                         = 0x00000001u,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT                         = 0x00000002u,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT                       = 0x00000020u,
    VK_SHARING_MODE_EXCLUSIVE                                = 0,
    VK_SHADER_STAGE_COMPUTE_BIT                              = 0x00000020u,
    VK_PIPELINE_BIND_POINT_COMPUTE                           = 1,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER                        = 7,
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT          = 0x00000002u,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY                          = 0,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT              = 0x00000001u,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT                     = 0x00000800u,
    VK_PIPELINE_STAGE_TRANSFER_BIT                           = 0x00001000u,
    VK_PIPELINE_STAGE_HOST_BIT                               = 0x00004000u,
    VK_ACCESS_SHADER_READ_BIT                                = 0x00000020u,
    VK_ACCESS_SHADER_WRITE_BIT                               = 0x00000040u,
    VK_ACCESS_TRANSFER_READ_BIT                              = 0x00000800u,
    VK_ACCESS_TRANSFER_WRITE_BIT                             = 0x00001000u,
    VK_ACCESS_HOST_READ_BIT                                  = 0x00002000u,
    VK_ACCESS_HOST_WRITE_BIT                                 = 0x00004000u,
    VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT = 0x00000001u,
    VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT      = 0x00000002u,
    VK_SUBGROUP_FEATURE_SHUFFLE_BIT                                 = 0x00000010u,
    VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT               = 0x00000001u
};

/* Core structs */
typedef struct {
    uint32_t    sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t    applicationVersion;
    const char *pEngineName;
    uint32_t    engineVersion;
    uint32_t    apiVersion;
} VkApplicationInfo;

typedef struct {
    uint32_t                 sType;
    const void              *pNext;
    VkFlags                  flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t                 enabledLayerCount;
    const char *const       *ppEnabledLayerNames;
    uint32_t                 enabledExtensionCount;
    const char *const       *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct {
    char     extensionName[VK_MAX_EXTENSION_NAME_SIZE];
    uint32_t specVersion;
} VkExtensionProperties;

typedef struct {
    _Alignas(8) uint32_t apiVersion;    /* limits holds VkDeviceSize: Khronos's struct aligns to 8 */
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char     deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint8_t  pipelineCacheUUID[VK_UUID_SIZE];
    uint32_t limits_align_pad;
    uint8_t  limits_pad0[28];
    uint32_t maxStorageBufferRange;
    uint8_t  limits_pad1[184];
    uint32_t maxComputeSharedMemorySize;
    uint32_t maxComputeWorkGroupCount[3];
    uint32_t maxComputeWorkGroupInvocations;
    uint32_t maxComputeWorkGroupSize[3];
    uint8_t  limits_pad2[256];
    uint8_t  sparseProperties[20];
    uint32_t tail_pad;
} VkPhysicalDeviceProperties;

typedef struct {
    uint32_t                   sType;
    void                      *pNext;
    VkPhysicalDeviceProperties properties;
} VkPhysicalDeviceProperties2;

typedef struct {
    uint32_t sType;
    void    *pNext;
    uint8_t  pad0[48];
    uint32_t subgroupSize;
    VkFlags  subgroupSupportedStages;
    VkFlags  subgroupSupportedOperations;
    uint8_t  pad1[36];
} VkPhysicalDeviceVulkan11Properties;

typedef struct {
    uint32_t sType;
    void    *pNext;
    uint32_t minSubgroupSize;
    uint32_t maxSubgroupSize;
    uint32_t maxComputeWorkgroupSubgroups;
    VkFlags  requiredSubgroupSizeStages;
    uint8_t  pad0[40];
    VkBool32 integerDotProduct4x8BitPackedSignedAccelerated;
    uint8_t  pad1[140];
} VkPhysicalDeviceVulkan13Properties;

typedef struct {
    VkBool32 raw[55]; /* 220 bytes */
} VkPhysicalDeviceFeatures;

typedef struct {
    uint32_t                 sType;
    void                    *pNext;
    VkPhysicalDeviceFeatures features;
    uint32_t                 tail_pad;
} VkPhysicalDeviceFeatures2;

typedef struct {
    uint32_t sType;
    void    *pNext;
    VkBool32 storageBuffer16BitAccess;
    uint8_t  pad0[44];
} VkPhysicalDeviceVulkan11Features;

typedef struct {
    uint32_t sType;
    void    *pNext;
    uint8_t  pad0[8];
    VkBool32 storageBuffer8BitAccess;
    uint8_t  pad1[16];
    VkBool32 shaderFloat16;
    VkBool32 shaderInt8;
    uint8_t  pad2[128];
    VkBool32 vulkanMemoryModel;
    uint8_t  pad3[24];
} VkPhysicalDeviceVulkan12Features;

typedef struct {
    uint32_t sType;
    void    *pNext;
    uint8_t  pad0[28];
    VkBool32 subgroupSizeControl;
    VkBool32 computeFullSubgroups;
    uint8_t  pad1[16];
    VkBool32 shaderIntegerDotProduct;
    uint8_t  pad2[8];
} VkPhysicalDeviceVulkan13Features;

typedef struct {
    uint32_t sType;
    void    *pNext;
    VkBool32 cooperativeMatrix;
    VkBool32 cooperativeMatrixRobustBufferAccess;
} VkPhysicalDeviceCooperativeMatrixFeaturesKHR;

typedef struct {
    uint32_t sType;
    void    *pNext;
    uint32_t MSize;
    uint32_t NSize;
    uint32_t KSize;
    uint32_t AType;
    uint32_t BType;
    uint32_t CType;
    uint32_t ResultType;
    VkBool32 saturatingAccumulation;
    uint32_t scope;
    uint32_t tail_pad;
} VkCooperativeMatrixPropertiesKHR;

typedef struct {
    VkFlags  queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties;

typedef struct {
    VkFlags  propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct {
    VkDeviceSize size;
    VkFlags      flags;
    uint32_t     pad;
} VkMemoryHeap;

typedef struct {
    uint32_t     memoryTypeCount;
    VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES];
    uint32_t     memoryHeapCount;
    VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;

typedef struct {
    uint32_t                         sType;
    void                            *pNext;
    VkPhysicalDeviceMemoryProperties memoryProperties;
} VkPhysicalDeviceMemoryProperties2;

typedef struct {
    uint32_t     sType;
    void        *pNext;
    VkDeviceSize heapBudget[VK_MAX_MEMORY_HEAPS];
    VkDeviceSize heapUsage[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryBudgetPropertiesEXT;

typedef struct {
    uint32_t     sType;
    const void  *pNext;
    VkFlags      flags;
    uint32_t     queueFamilyIndex;
    uint32_t     queueCount;
    const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct {
    uint32_t                        sType;
    const void                     *pNext;
    VkFlags                         flags;
    uint32_t                        queueCreateInfoCount;
    const VkDeviceQueueCreateInfo  *pQueueCreateInfos;
    uint32_t                        enabledLayerCount;
    const char *const              *ppEnabledLayerNames;
    uint32_t                        enabledExtensionCount;
    const char *const              *ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct {
    uint32_t        sType;
    const void     *pNext;
    VkFlags         flags;
    VkDeviceSize    size;
    VkFlags         usage;
    uint32_t        sharingMode;
    uint32_t        queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t     memoryTypeBits;
    uint32_t     pad;
} VkMemoryRequirements;

typedef struct {
    uint32_t     sType;
    const void  *pNext;
    VkDeviceSize allocationSize;
    uint32_t     memoryTypeIndex;
    uint32_t     pad;
} VkMemoryAllocateInfo;

typedef struct {
    uint32_t       sType;
    const void    *pNext;
    VkDeviceMemory memory;
    VkDeviceSize   offset;
    VkDeviceSize   size;
} VkMappedMemoryRange;

typedef struct {
    uint32_t        sType;
    const void     *pNext;
    VkFlags         flags;
    size_t          codeSize;
    const uint32_t *pCode;
} VkShaderModuleCreateInfo;

typedef struct {
    uint32_t    binding;
    uint32_t    descriptorType;
    uint32_t    descriptorCount;
    VkFlags     stageFlags;
    const void *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct {
    uint32_t                            sType;
    const void                         *pNext;
    VkFlags                             flags;
    uint32_t                            bindingCount;
    const VkDescriptorSetLayoutBinding *pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct {
    VkFlags  stageFlags;
    uint32_t offset;
    uint32_t size;
} VkPushConstantRange;

typedef struct {
    uint32_t                     sType;
    const void                  *pNext;
    VkFlags                      flags;
    uint32_t                     setLayoutCount;
    const VkDescriptorSetLayout *pSetLayouts;
    uint32_t                     pushConstantRangeCount;
    const VkPushConstantRange   *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct {
    uint32_t constantID;
    uint32_t offset;
    size_t   size;
} VkSpecializationMapEntry;

typedef struct {
    uint32_t                        mapEntryCount;
    const VkSpecializationMapEntry *pMapEntries;
    size_t                          dataSize;
    const void                     *pData;
} VkSpecializationInfo;

typedef struct {
    uint32_t    sType;
    const void *pNext;
    uint32_t    requiredSubgroupSize;
    uint32_t    pad;
} VkPipelineShaderStageRequiredSubgroupSizeCreateInfo;

typedef struct {
    uint32_t                    sType;
    const void                 *pNext;
    VkFlags                     flags;
    VkFlags                     stage;
    VkShaderModule              module;
    const char                 *pName;
    const VkSpecializationInfo *pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct {
    uint32_t                        sType;
    const void                     *pNext;
    VkFlags                         flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout                layout;
    VkPipeline                      basePipelineHandle;
    int32_t                         basePipelineIndex;
    uint32_t                        pad;
} VkComputePipelineCreateInfo;

typedef struct {
    uint32_t type;
    uint32_t descriptorCount;
} VkDescriptorPoolSize;

typedef struct {
    uint32_t                    sType;
    const void                 *pNext;
    VkFlags                     flags;
    uint32_t                    maxSets;
    uint32_t                    poolSizeCount;
    const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct {
    uint32_t                     sType;
    const void                  *pNext;
    VkDescriptorPool             descriptorPool;
    uint32_t                     descriptorSetCount;
    const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct {
    VkBuffer     buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct {
    uint32_t                      sType;
    const void                   *pNext;
    VkDescriptorSet               dstSet;
    uint32_t                      dstBinding;
    uint32_t                      dstArrayElement;
    uint32_t                      descriptorCount;
    uint32_t                      descriptorType;
    const void                   *pImageInfo;
    const VkDescriptorBufferInfo *pBufferInfo;
    const void                   *pTexelBufferView;
} VkWriteDescriptorSet;

typedef struct {
    uint32_t    sType;
    const void *pNext;
    VkFlags     flags;
    uint32_t    queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct {
    uint32_t      sType;
    const void   *pNext;
    VkCommandPool commandPool;
    uint32_t      level;
    uint32_t      commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct {
    uint32_t    sType;
    const void *pNext;
    VkFlags     flags;
    const void *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct {
    uint32_t              sType;
    const void           *pNext;
    uint32_t              waitSemaphoreCount;
    const uint64_t       *pWaitSemaphores;
    const VkFlags        *pWaitDstStageMask;
    uint32_t              commandBufferCount;
    const VkCommandBuffer *pCommandBuffers;
    uint32_t              signalSemaphoreCount;
    const uint64_t       *pSignalSemaphores;
} VkSubmitInfo;

typedef struct {
    uint32_t    sType;
    const void *pNext;
    VkFlags     flags;
    uint32_t    pad;
} VkFenceCreateInfo;

typedef struct {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
} VkBufferCopy;

typedef struct {
    uint32_t    sType;
    const void *pNext;
    VkFlags     srcAccessMask;
    VkFlags     dstAccessMask;
} VkMemoryBarrier;

/* Function pointer types */
typedef void (VKAPI_PTR *PFN_vkVoidFunction)(void);
typedef PFN_vkVoidFunction (VKAPI_PTR *PFN_vkGetInstanceProcAddr)(VkInstance, const char *);
typedef PFN_vkVoidFunction (VKAPI_PTR *PFN_vkGetDeviceProcAddr)(VkDevice, const char *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
typedef void (VKAPI_PTR *PFN_vkDestroyInstance)(VkInstance, const void *);
typedef VkResult (VKAPI_PTR *PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef void (VKAPI_PTR *PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties *);
typedef void (VKAPI_PTR *PFN_vkGetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2 *);
typedef void (VKAPI_PTR *PFN_vkGetPhysicalDeviceFeatures2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2 *);
typedef void (VKAPI_PTR *PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
typedef void (VKAPI_PTR *PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
typedef void (VKAPI_PTR *PFN_vkGetPhysicalDeviceMemoryProperties2)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2 *);
typedef VkResult (VKAPI_PTR *PFN_vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char *, uint32_t *, VkExtensionProperties *);
typedef VkResult (VKAPI_PTR *PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)(VkPhysicalDevice, uint32_t *, VkCooperativeMatrixPropertiesKHR *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
typedef void (VKAPI_PTR *PFN_vkDestroyDevice)(VkDevice, const void *);
typedef void (VKAPI_PTR *PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);
typedef VkResult (VKAPI_PTR *PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
typedef VkResult (VKAPI_PTR *PFN_vkQueueWaitIdle)(VkQueue);
typedef VkResult (VKAPI_PTR *PFN_vkDeviceWaitIdle)(VkDevice);
typedef VkResult (VKAPI_PTR *PFN_vkCreateFence)(VkDevice, const VkFenceCreateInfo *, const void *, VkFence *);
typedef void (VKAPI_PTR *PFN_vkDestroyFence)(VkDevice, VkFence, const void *);
typedef VkResult (VKAPI_PTR *PFN_vkResetFences)(VkDevice, uint32_t, const VkFence *);
typedef VkResult (VKAPI_PTR *PFN_vkWaitForFences)(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
typedef VkResult (VKAPI_PTR *PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
typedef void (VKAPI_PTR *PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const void *);
typedef void (VKAPI_PTR *PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
typedef VkResult (VKAPI_PTR *PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
typedef void (VKAPI_PTR *PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const void *);
typedef VkResult (VKAPI_PTR *PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (VKAPI_PTR *PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
typedef void (VKAPI_PTR *PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkResult (VKAPI_PTR *PFN_vkFlushMappedMemoryRanges)(VkDevice, uint32_t, const VkMappedMemoryRange *);
typedef VkResult (VKAPI_PTR *PFN_vkInvalidateMappedMemoryRanges)(VkDevice, uint32_t, const VkMappedMemoryRange *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo *, const void *, VkShaderModule *);
typedef void (VKAPI_PTR *PFN_vkDestroyShaderModule)(VkDevice, VkShaderModule, const void *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const void *, VkDescriptorSetLayout *);
typedef void (VKAPI_PTR *PFN_vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void *);
typedef VkResult (VKAPI_PTR *PFN_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo *, const void *, VkPipelineLayout *);
typedef void (VKAPI_PTR *PFN_vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *, const void *, VkPipeline *);
typedef void (VKAPI_PTR *PFN_vkDestroyPipeline)(VkDevice, VkPipeline, const void *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo *, const void *, VkDescriptorPool *);
typedef void (VKAPI_PTR *PFN_vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void *);
typedef VkResult (VKAPI_PTR *PFN_vkResetDescriptorPool)(VkDevice, VkDescriptorPool, VkFlags);
typedef VkResult (VKAPI_PTR *PFN_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
typedef void (VKAPI_PTR *PFN_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
typedef VkResult (VKAPI_PTR *PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
typedef void (VKAPI_PTR *PFN_vkDestroyCommandPool)(VkDevice, VkCommandPool, const void *);
typedef VkResult (VKAPI_PTR *PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
typedef void (VKAPI_PTR *PFN_vkFreeCommandBuffers)(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer *);
typedef VkResult (VKAPI_PTR *PFN_vkResetCommandBuffer)(VkCommandBuffer, VkFlags);
typedef VkResult (VKAPI_PTR *PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
typedef VkResult (VKAPI_PTR *PFN_vkEndCommandBuffer)(VkCommandBuffer);
typedef void (VKAPI_PTR *PFN_vkCmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline);
typedef void (VKAPI_PTR *PFN_vkCmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);
typedef void (VKAPI_PTR *PFN_vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void *);
typedef void (VKAPI_PTR *PFN_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
typedef void (VKAPI_PTR *PFN_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy *);
typedef void (VKAPI_PTR *PFN_vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *);

#endif /* PK_VK_MIN_H */
