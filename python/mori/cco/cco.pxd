# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
# distutils: language = c++

from libc.stdint cimport intptr_t, uint32_t, uint64_t
from libc.stddef cimport size_t
from libcpp cimport bool as cbool

cdef extern from "mori/cco/cco.hpp" namespace "mori::cco":

    unsigned int CCO_API_MAGIC
    unsigned int CCO_API_VERSION

    ctypedef enum ccoGdaConnectionType:
        CCO_GDA_CONNECTION_NONE
        CCO_GDA_CONNECTION_FULL
        CCO_GDA_CONNECTION_CROSSNODE
        CCO_GDA_CONNECTION_RAIL

    ctypedef enum ccoProviderType:
        CCO_PROVIDER_UNKNOWN
        CCO_PROVIDER_MLX5
        CCO_PROVIDER_BNXT
        CCO_PROVIDER_PSD
        CCO_PROVIDER_IBVERBS

    cdef cppclass ccoComm:
        pass

    cdef struct ccoIbgdaWin:
        uint32_t* peerRkeys
        uint32_t lkey
        uint32_t iovaBias

    cdef struct ccoWindowDevice:
        char* winBase
        uint32_t stride4G
        int lsaRank
        ccoIbgdaWin ibgdaWin

    ctypedef ccoWindowDevice* ccoWindow_t

    cdef struct ccoWindowTableNode:
        pass

    cdef cppclass RdmaEndpointDevice:
        pass

cdef extern from "mori/cco/cco.hpp" namespace "anvil":
    cdef cppclass SdmaQueueDeviceHandle:
        pass

cdef extern from "mori/cco/cco.hpp" namespace "mori::cco":

    cdef struct ccoUniqueId:
        char internal[128]

    cdef struct ccoDevResourceRequirements:
        pass

    cdef struct ccoIbgdaContext:
        RdmaEndpointDevice* endpoints
        int numQpPerPe
        int signalCount
        uint64_t* signalBuf
        uint64_t* signalShadows
        int counterCount
        uint64_t* counterBuf

    cdef struct ccoLsaBarrierHandle:
        uint32_t bufOffset
        int nBarriers

    cdef struct ccoGdaBarrierHandle:
        uint32_t signal0
        int nBarriers

    cdef struct ccoSdmaContext:
        uint32_t sdmaNumQueue
        uint32_t sdmaPairedEngines
        SdmaQueueDeviceHandle** deviceHandles
        uint64_t* signalBuf
        uint64_t** peerSignalPtrs

    cdef struct ccoDevCommRequirements:
        size_t size
        uint32_t magic
        uint32_t version
        ccoDevResourceRequirements* resourceRequirementsList
        ccoGdaConnectionType gdaConnectionType
        int gdaContextCount
        int gdaSignalCount
        int gdaCounterCount
        int gdaQueueDepth
        int gdaTrafficClass
        int lsaBarrierCount
        int railGdaBarrierCount
        int sdmaQueueCount
        int barrierCount

    cdef struct ccoDevComm:
        int rank
        int worldSize
        int lsaSize
        int lsaRank
        int myNodeStart
        ccoGdaConnectionType gdaConnType
        void* flatBase
        size_t perRankSize
        ccoWindowTableNode* windowTable
        ccoWindowDevice resourceWindow_inlined
        ccoIbgdaContext ibgda
        ccoLsaBarrierHandle lsaBarrier
        ccoGdaBarrierHandle railGdaBarrier
        ccoLsaBarrierHandle hybridLsaBarrier
        ccoGdaBarrierHandle hybridRailGdaBarrier
        ccoSdmaContext sdma

    int ccoGetUniqueId(ccoUniqueId* uniqueId) except + nogil
    int ccoCommCreate(const ccoUniqueId& uniqueId, int nRanks, int rank,
                      size_t perRankVmmSize, ccoComm** outComm) except + nogil
    int ccoCommDestroy(ccoComm* comm) except + nogil
    int ccoCommLsaSize(const ccoComm* comm) nogil
    int ccoMemAlloc(ccoComm* comm, size_t size, void** outPtr) except + nogil
    ctypedef enum ccoMemType:
        CCO_MEM_DEFAULT
        CCO_MEM_CACHED
        CCO_MEM_UNCACHED

    int ccoMemAllocEx(ccoComm* comm, size_t size, ccoMemType type, void** outPtr) except + nogil
    int ccoMemIsUncached(ccoComm* comm, const void* ptr, cbool* uncached) except + nogil
    int ccoWindowUncached() nogil
    int ccoMemImport(ccoComm* comm, void* externalPtr, size_t size, void** outPtr) except + nogil
    int ccoMemFree(ccoComm* comm, void* ptr) except + nogil
    int ccoWindowRegister(ccoComm* comm, size_t size,
                          ccoWindow_t* outWin, void** outLocalPtr) except + nogil
    int ccoWindowRegister(ccoComm* comm, void* ptr, size_t size,
                          ccoWindow_t* outWin) except + nogil
    int ccoWindowRegister(ccoComm* comm, void* externalPtr, size_t size,
                          ccoWindow_t* outWin, void** outLocalPtr) except + nogil
    int ccoWindowDeregister(ccoComm* comm, ccoWindow_t win) except + nogil
    int ccoDevCommCreate(ccoComm* comm, const ccoDevCommRequirements* reqs,
                         ccoDevComm* outDevComm) except + nogil
    int ccoDevCommDestroy(ccoComm* comm, ccoDevComm* devComm) except + nogil
    ccoDevComm* ccoDevCommCopyToDevice(const ccoDevComm* host) except + nogil
    void ccoDevCommFreeDeviceCopy(ccoDevComm* devicePtr) except + nogil
    ctypedef enum ccoCommFaultCode:
        CCO_COMM_OK
        CCO_COMM_TIMEOUT
        CCO_COMM_ABORTED
        CCO_COMM_NETWORK
    cdef struct ccoCommFault:
        int code
        int peer
        char where[9]
    int ccoCommSetWaitTimeout(ccoComm* comm, double seconds) nogil
    int ccoCommAbort(ccoComm* comm) nogil
    int ccoCommGetFault(ccoComm* comm, ccoCommFault* fault) nogil
    int ccoCommClearFault(ccoComm* comm) nogil
    int ccoCommSkipRanks(ccoComm* comm, const uint64_t* ranks) nogil
    int ccoBarrierAll(ccoComm* comm) except + nogil
    int ccoAllgather(ccoComm* comm, const void* mine, void* all, size_t bytes) except + nogil


cdef class UniqueId:
    cdef ccoUniqueId _uid

cdef class Comm:
    cdef ccoComm* _ptr

cdef class DevCommRequirements:
    cdef ccoDevCommRequirements _reqs

cdef class DevComm:
    cdef ccoDevComm _dc          # host shadow (for DevCommDestroy + property access)
    cdef ccoDevComm* _device_ptr  # device copy (for kernel pointer arguments)
    cdef object _comm
