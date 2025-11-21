#ifndef UTILS_H
#define UTILS_H

#include <mpi.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <unistd.h>
#include <assert.h>

typedef unsigned int uint;

// --- TOPOLOGY & PENALTY CONFIGURATION ---
extern int g_apply_penalty;
extern int g_penalty_us;
extern int g_group_size;

static int Managed_Sendrecv(const void *sendbuf, int sendcount, MPI_Datatype sendtype, int dest, int sendtag,
                     void *recvbuf, int recvcount, MPI_Datatype recvtype, int source, int recvtag,
                     MPI_Comm comm, MPI_Status *status) {
    if (g_apply_penalty) {
        int my_rank;
        MPI_Comm_rank(comm, &my_rank);
        if ((my_rank / g_group_size) != (dest / g_group_size) || 
            (my_rank / g_group_size) != (source / g_group_size)) {
            usleep(g_penalty_us);
        }
    }
    return MPI_Sendrecv(sendbuf, sendcount, sendtype, dest, sendtag,
                        recvbuf, recvcount, recvtype, source, recvtag,
                        comm, status);
}

// --- BINE MATH HELPERS ---

static int log_2(int n) {
    int targetlevel = 0;
    while (n >>= 1) ++targetlevel;
    return targetlevel;
}

static int mod(int a, int b) {
    int r = a % b;
    return r < 0 ? r + b : r;
}

static int in_range(int val, int bits) {
    // In Bine, we check if the negabinary representation fits in 'bits'
    // For simplicity in this simulation, we return 1 as we enforce Power of 2 sizes
    return 1; 
}

// Correct C implementation of binary to negabinary (Base -2)
static int binary_to_negabinary(int value) {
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

static int negabinary_to_binary(int nb) {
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

// FIXED: Implements the threshold 'm' logic from the paper (Section 2.3.1)
static uint remap_rank(int size, int rank) {
    // 1. Calculate max positive number 'm' for log2(size) bits
    // m has 1s in all even positions (0x5555...) masked by the number of bits
    int bits = log_2(size);
    int m = 0;
    for(int i=0; i<bits; i+=2) {
        m |= (1 << i); 
    }

    // 2. If rank > m, use negabinary of (rank - size) (negative representation)
    // Otherwise use standard negabinary
    if (rank > m) {
        return binary_to_negabinary(rank - size);
    } else {
        return binary_to_negabinary(rank);
    }
}

static int remap_distance_doubling(int val) {
    return val; 
}

#endif