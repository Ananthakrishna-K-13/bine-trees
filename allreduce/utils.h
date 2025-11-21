#ifndef UTILS_H
#define UTILS_H

#include <mpi.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <unistd.h>
#include <assert.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

// --- GLOBAL SHARED VARIABLES ---
extern int g_apply_penalty;
extern int g_penalty_us;
extern int g_group_size;

// --- PENALTY LOGIC ---
static inline int Managed_Sendrecv(const void *sendbuf, int sendcount, MPI_Datatype sendtype, int dest, int sendtag,
                                   void *recvbuf, int recvcount, MPI_Datatype recvtype, int source, int recvtag,
                                   MPI_Comm comm, MPI_Status *status) {
    if (g_apply_penalty) {
        int my_rank;
        MPI_Comm_rank(comm, &my_rank);
        int my_grp = my_rank / g_group_size;
        
        // Check Send Penalty
        if (dest != MPI_PROC_NULL) {
            int dst_grp = dest / g_group_size;
            if (my_grp != dst_grp) usleep(g_penalty_us);
        }
        // Check Recv Penalty (if distinct transaction)
        if (source != MPI_PROC_NULL && source != dest) {
             int src_grp = source / g_group_size;
             if (my_grp != src_grp) usleep(g_penalty_us);
        }
    }
    return MPI_Sendrecv(sendbuf, sendcount, sendtype, dest, sendtag,
                        recvbuf, recvcount, recvtype, source, recvtag,
                        comm, status);
}

// Wrapper for Send
static inline int Managed_Send(const void *buf, int count, MPI_Datatype datatype, int dest, int tag, MPI_Comm comm) {
    return Managed_Sendrecv(buf, count, datatype, dest, tag, 
                            NULL, 0, MPI_BYTE, MPI_PROC_NULL, 0, comm, MPI_STATUS_IGNORE);
}

// Wrapper for Recv
static inline int Managed_Recv(void *buf, int count, MPI_Datatype datatype, int source, int tag, MPI_Comm comm, MPI_Status *status) {
    return Managed_Sendrecv(NULL, 0, MPI_BYTE, MPI_PROC_NULL, 0, 
                            buf, count, datatype, source, tag, comm, status);
}

// --- MATH HELPERS ---

// Calculate log2 floor
static inline int log_2(int n) {
    int targetlevel = 0;
    while (n >>= 1) ++targetlevel;
    return targetlevel;
}

// Calculate highest bit index (Required by Rabenseifner)
static inline int hibit(int n, int high) {
    int i;
    for(i = high; i >= 0; i--) {
        if (n & (1 << i)) return i;
    }
    return -1;
}

static inline int is_power_of_two(int n) {
    return (n > 0) && ((n & (n - 1)) == 0);
}

static inline int mod(int a, int b) {
    int r = a % b;
    return r < 0 ? r + b : r;
}

// Standard Recursive Doubling Partner Index
static inline int pi(int rank, int step, int size) {
    int mask = 1 << step;
    return rank ^ mask;
}

// --- BINE MAPPING HELPERS ---

static inline int binary_to_negabinary(int value) {
    int result = 0;
    int mask = 1;
    while (value != 0) {
        if (abs(value) % 2 != 0) {
            value--;
            result |= mask;
        }
        value /= -2;
        mask <<= 1;
    }
    return result;
}

static inline int negabinary_to_binary(int nb) {
    int res = 0;
    int base = 1;
    int temp = nb;
    while (temp) {
        if (temp & 1) res += base;
        base *= -2;
        temp >>= 1;
    }
    return res;
}

// Physical -> Virtual
static inline uint32_t remap_rank(uint32_t size, uint32_t rank) {
    int bits = log_2(size);
    int m = 0;
    for(int i=0; i<bits; i+=2) m |= (1 << i); 

    if (rank > m) {
        return binary_to_negabinary((int)rank - (int)size);
    } else {
        return binary_to_negabinary((int)rank);
    }
}

// Virtual -> Physical
static inline uint32_t unmap_rank(uint32_t size, uint32_t vrank) {
    int val = negabinary_to_binary(vrank);
    if (val < 0) return (uint32_t)(val + (int)size);
    if (val >= (int)size) return (uint32_t)(val - (int)size);
    return (uint32_t)val;
}

// --- MEMORY HELPERS ---

static inline int copy_buffer(char *src, char *dst, size_t count, MPI_Datatype dtype) {
    return MPI_Sendrecv(src, count, dtype, 0, 0, 
                        dst, count, dtype, 0, 0, 
                        MPI_COMM_SELF, MPI_STATUS_IGNORE);
}

// Helper to calculate true extent and span (Required by Rabenseifner)
static inline ptrdiff_t datatype_span(MPI_Datatype type, size_t count, ptrdiff_t *gap) {
    ptrdiff_t true_lb, true_extent, lb, extent;
    MPI_Type_get_true_extent(type, &true_lb, &true_extent);
    MPI_Type_get_extent(type, &lb, &extent);
    *gap = true_lb - lb;
    return true_extent + extent * (count - 1);
}

#endif