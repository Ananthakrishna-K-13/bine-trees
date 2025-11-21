#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "utils.h"

// Tuning Constants
#define WARMUP_ITER 10
#define TEST_ITER   30

int g_apply_penalty = 0;
int g_penalty_us = 5000;  // Default 5ms
int g_group_size = 1;     // Default group size

// Function Prototypes
int alltoall_standard(const void *sbuf, size_t scount, MPI_Datatype sdtype, 
                      void* rbuf, size_t rcount, MPI_Datatype rdtype, MPI_Comm comm);
int alltoall_pairwise(const void *sbuf, size_t scount, MPI_Datatype sdtype, 
                      void* rbuf, size_t rcount, MPI_Datatype rdtype, MPI_Comm comm);
int alltoall_bine(const void *sendbuf, size_t s_count, MPI_Datatype s_dtype,
                   void *recvbuf, size_t r_count, MPI_Datatype r_dtype, MPI_Comm comm);

void run_test(int rank, int size, size_t count, int use_penalty) {
    int *sbuf = malloc(count * size * sizeof(int));
    int *rbuf = malloc(count * size * sizeof(int));
    
    // Init Data
    for (int i=0; i<count*size; i++) sbuf[i] = rank + i;
    
    // Set Penalty Global
    g_apply_penalty = use_penalty;

    double start, end, total_time;
    int i;

    // ======================================================
    // 1. Standard MPI
    // ======================================================
    if (!use_penalty) {
        // Warm-up
        for(i = 0; i < WARMUP_ITER; i++) {
            alltoall_standard(sbuf, count, MPI_INT, rbuf, count, MPI_INT, MPI_COMM_WORLD);
        }

        // Measurement
        total_time = 0.0;
        for(i = 0; i < TEST_ITER; i++) {
            MPI_Barrier(MPI_COMM_WORLD); // Sync before timing
            start = MPI_Wtime();
            alltoall_standard(sbuf, count, MPI_INT, rbuf, count, MPI_INT, MPI_COMM_WORLD);
            end = MPI_Wtime();
            total_time += (end - start);
        }
        
        if(rank == 0) {
            printf("Standard MPI  | Penalty: %s | Avg Time: %f\n", 
                   use_penalty?"ON ":"OFF", total_time / TEST_ITER);
        }
    }

    // ======================================================
    // 2. Pairwise
    // ======================================================
    
    // Warm-up
    for(i = 0; i < WARMUP_ITER; i++) {
        alltoall_pairwise(sbuf, count, MPI_INT, rbuf, count, MPI_INT, MPI_COMM_WORLD);
    }

    // Measurement
    total_time = 0.0;
    for(i = 0; i < TEST_ITER; i++) {
        MPI_Barrier(MPI_COMM_WORLD); // Sync before timing
        start = MPI_Wtime();
        alltoall_pairwise(sbuf, count, MPI_INT, rbuf, count, MPI_INT, MPI_COMM_WORLD);
        end = MPI_Wtime();
        total_time += (end - start);
    }

    if(rank == 0) {
        printf("Pairwise      | Penalty: %s | Avg Time: %f\n", 
               use_penalty?"ON ":"OFF", total_time / TEST_ITER);
    }

    // ======================================================
    // 3. Bine Tree
    // ======================================================
    
    // Warm-up
    for(i = 0; i < WARMUP_ITER; i++) {
        alltoall_bine(sbuf, count, MPI_INT, rbuf, count, MPI_INT, MPI_COMM_WORLD);
    }

    // Measurement
    total_time = 0.0;
    int err = MPI_SUCCESS;
    for(i = 0; i < TEST_ITER; i++) {
        MPI_Barrier(MPI_COMM_WORLD); // Sync before timing
        start = MPI_Wtime();
        err = alltoall_bine(sbuf, count, MPI_INT, rbuf, count, MPI_INT, MPI_COMM_WORLD);
        end = MPI_Wtime();
        total_time += (end - start);
        
        if(err != MPI_SUCCESS) break; 
    }

    if (err == MPI_SUCCESS) {
        if(rank == 0) {
            printf("Bine Tree     | Penalty: %s | Avg Time: %f\n", 
                   use_penalty?"ON ":"OFF", total_time / TEST_ITER);
        }
    } else {
        if(rank == 0) printf("Bine Tree     | FAILED\n");
    }

    free(sbuf);
    free(rbuf);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank == 0) {
        printf("=== Alltoall Algorithm Comparison ===\n");
        printf("Nodes: %d, Group Size (Topology): %d\n", size, g_group_size);
        printf("Data size per peer: 1024 ints\n");
        printf("Global Link Latency Penalty: %d us\n", g_penalty_us);
        printf("Iterations: %d Warm-up / %d Test\n\n", WARMUP_ITER, TEST_ITER);
    }

    // Run without penalty (Algorithm overhead check)
    run_test(rank, size, 1024, 0);
    
    if(rank==0) printf("-------------------------------------\n");

    // Run with penalty (Topology aware check)
    run_test(rank, size, 1024, 1);

    MPI_Finalize();
    return 0;
}