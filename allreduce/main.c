#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "utils.h"

// --- DEFINE GLOBALS ---
int g_apply_penalty = 0;
int g_penalty_us = 1000; 
int g_group_size = 2;    

// Tuning
#define WARMUP 10
#define ITER   30
#define DATA_COUNT 1024*1024*4

// Algo Prototypes
int allreduce_standard(const void *sbuf, void *rbuf, size_t count, MPI_Datatype dtype, MPI_Op op, MPI_Comm comm);
int allreduce_rabenseifner(const void *sbuf, void *rbuf, size_t count, MPI_Datatype dtype, MPI_Op op, MPI_Comm comm);
int allreduce_bine(const void *sbuf, void *rbuf, size_t count, MPI_Datatype dtype, MPI_Op op, MPI_Comm comm);

void run_benchmark(int rank, int size, size_t count, int penalty) {
    g_apply_penalty = penalty;
    
    int *sbuf = malloc(count * sizeof(int));
    int *rbuf = malloc(count * sizeof(int));
    
    // Init
    for(size_t i=0; i<count; i++) sbuf[i] = rank + i;

    double start, end, total;
    int err = MPI_SUCCESS;

    // -------------------------------------------------
    // 1. Standard MPI (Hardware Baseline)
    // -------------------------------------------------
    if (!penalty) {
        for(int i=0; i<WARMUP; i++) allreduce_standard(sbuf, rbuf, count, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        
        total = 0;
        for(int i=0; i<ITER; i++) {
            MPI_Barrier(MPI_COMM_WORLD);
            start = MPI_Wtime();
            allreduce_standard(sbuf, rbuf, count, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            end = MPI_Wtime();
            total += (end - start);
        }
        if(rank==0) printf("Standard MPI    | Penalty: OFF | Avg: %f\n", total/ITER);
    }

    // -------------------------------------------------
    // 2. Rabenseifner (Recursive Doubling / Bandwidth)
    // -------------------------------------------------
    for(int i=0; i<WARMUP; i++) allreduce_rabenseifner(sbuf, rbuf, count, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    
    total = 0;
    for(int i=0; i<ITER; i++) {
        MPI_Barrier(MPI_COMM_WORLD);
        start = MPI_Wtime();
        allreduce_rabenseifner(sbuf, rbuf, count, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        end = MPI_Wtime();
        total += (end - start);
    }
    if(rank==0) printf("Rabenseifner    | Penalty: %s | Avg: %f\n", penalty?"ON ":"OFF", total/ITER);

    // -------------------------------------------------
    // 3. Bine (Bandwidth + Remap Locality)
    // -------------------------------------------------
    for(int i=0; i<WARMUP; i++) allreduce_bine(sbuf, rbuf, count, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    total = 0;
    for(int i=0; i<ITER; i++) {
        MPI_Barrier(MPI_COMM_WORLD);
        start = MPI_Wtime();
        err = allreduce_bine(sbuf, rbuf, count, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        end = MPI_Wtime();
        total += (end - start);
        if(err != MPI_SUCCESS) break;
    }
    if(rank==0) {
        if(err == MPI_SUCCESS) 
            printf("Bine (Remap)    | Penalty: %s | Avg: %f\n", penalty?"ON ":"OFF", total/ITER);
        else
            printf("Bine (Remap)    | FAILED (Ensure Power of 2 nodes)\n");
    }

    free(sbuf);
    free(rbuf);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if(rank == 0) {
        printf("=== Allreduce Comparison (Size: %d ints) ===\n", DATA_COUNT);
        printf("Nodes: %d, Group Size: %d, Penalty: %d us\n\n", size, g_group_size, g_penalty_us);
    }

    run_benchmark(rank, size, DATA_COUNT, 0); // No Penalty
    if(rank==0) printf("----------------------------------------\n");
    run_benchmark(rank, size, DATA_COUNT, 1); // Penalty

    MPI_Finalize();
    return 0;
}