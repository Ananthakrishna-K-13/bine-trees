#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h> // for memcpy, memcmp
#include <limits.h> // for CHAR_BIT
#include <stddef.h> // for ptrdiff_t
#include <stdint.h> // for uint32_t, int32_t
#include <assert.h> // for assert
#include <unistd.h> // for usleep()

// --- Simulation Parameters ---
#define NUM_GROUPS 4
#define GLOBAL_LINK_LATENCY_US 1000


// --- Helper Functions ---
static int rhos[20] = {1, -1, 3, -5, 11, -21, 43, -85, 171, -341, 683, -1365, 2731, -5461, 10923, -21845, 43691, -87381, 174763, -349525};
static inline int mod(int a, int b){ int r = a % b; return r < 0 ? r + b : r; }
static inline int is_power_of_two(int v) { return v > 0 && (v & (v - 1)) == 0; }
static inline int log_2(int v) { if(v<=0 || !is_power_of_two(v)) return -1; int l=0; v>>=1; while(v) {l++; v>>=1;} return l;}
static inline int pi(int r, int s, int sz) { if(s>=20) MPI_Abort(MPI_COMM_WORLD,1); int d = (r&1)?(r-rhos[s]):(r+rhos[s]); d%=sz; return (d<0)?d+sz:d; }
static inline int copy_buffer(const void *s, void *r, size_t c, MPI_Datatype d) { int sz; MPI_Type_size(d, &sz); memcpy(r, s, c*sz); return MPI_SUCCESS; }
static inline ptrdiff_t datatype_span(MPI_Datatype d, size_t c, ptrdiff_t *g) { *g=0; if(c==0) return 0; MPI_Aint lb,ext,tlb,text; MPI_Type_get_extent(d,&lb,&ext); MPI_Type_get_true_extent(d,&tlb,&text); *g=tlb; return text+ext*(c-1); }


// --- Simulation Functions ---

static inline int get_group_id(int rank, int world_size) {
    int ranks_per_group = (world_size + NUM_GROUPS - 1) / NUM_GROUPS;
    return rank / ranks_per_group;
}

typedef int (*SendRecv_Func)(
    const void *, int, MPI_Datatype, int, int,
    void *, int, MPI_Datatype, int, int,
    MPI_Comm, MPI_Status *);

int Simulated_MPI_Sendrecv(
    const void *sendbuf, int sendcount, MPI_Datatype sendtype, int dest, int sendtag,
    void *recvbuf, int recvcount, MPI_Datatype recvtype, int source, int recvtag,
    MPI_Comm comm, MPI_Status *status) 
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (GLOBAL_LINK_LATENCY_US > 0 && dest != MPI_PROC_NULL && source != MPI_PROC_NULL) {
        int my_group = get_group_id(rank, size);
        int dest_group = get_group_id(dest, size);
        if (my_group != dest_group) {
            usleep(GLOBAL_LINK_LATENCY_US);
        }
    }
    return MPI_Sendrecv(sendbuf, sendcount, sendtype, dest, sendtag,
                        recvbuf, recvcount, recvtype, source, recvtag,
                        comm, status);
}


// --- Algorithms (Simulated) ---
 
/**
 * @brief STAND-IN for default MPI: classic recursiveive doubling.
 */
int allreduce_recursiveive_doubling_sim(const void *sbuf, void *rbuf, size_t count, 
                                     MPI_Datatype dtype, MPI_Op op, MPI_Comm comm, 
                                     SendRecv_Func sendrecv_func) 
{
    int rank, size, ret, distance, remote;
    char *tmpsend = NULL, *tmprecv = NULL, *inplacebuf_free = NULL;
    ptrdiff_t span, gap;

    MPI_Comm_size(comm, &size);
    MPI_Comm_rank(comm, &rank);
    assert(is_power_of_two(size));

    span = datatype_span(dtype, count, &gap);
    inplacebuf_free = (char*) malloc(span + gap);
    if(NULL == inplacebuf_free) { return MPI_ERR_NO_MEM; }
    char* inplacebuf = inplacebuf_free + gap;

    if(MPI_IN_PLACE == sbuf) { ret = copy_buffer((char*)rbuf, inplacebuf, count, dtype); }
    else { ret = copy_buffer((char*)sbuf, inplacebuf, count, dtype); }
    if (ret != MPI_SUCCESS) { free(inplacebuf_free); return ret; }

    tmpsend = (char*) inplacebuf;
    tmprecv = (char*) rbuf;

    for(distance = 1; distance < size; distance <<= 1) {
        remote = rank ^ distance;
        ret = sendrecv_func(tmpsend, count, dtype, remote, 0,
                            tmprecv, count, dtype, remote, 0,
                            comm, MPI_STATUS_IGNORE);
        if(MPI_SUCCESS != ret) { free(inplacebuf_free); MPI_Abort(comm, ret); }
        MPI_Reduce_local((char *) tmprecv, (char *) tmpsend, count, dtype, op);
    }

    if(tmpsend != rbuf) { ret = copy_buffer(tmpsend, (char*)rbuf, count, dtype); }
    free(inplacebuf_free);
    return ret;
}


/**
 * @brief Bine Allreduce (Simulated)
 */
int allreduce_bine_sim(const void *sbuf, void *rbuf, size_t count, 
                       MPI_Datatype dtype, MPI_Op op, MPI_Comm comm, 
                       SendRecv_Func sendrecv_func) 
{
    int rank, size, ret, steps, s, dest;
    char *tmpsend = NULL, *tmprecv = NULL, *inplacebuf_free = NULL;
    ptrdiff_t span, gap;

    MPI_Comm_size(comm, &size);
    MPI_Comm_rank(comm, &rank);

    steps = log_2(size);
    assert(steps >= 0); // Confirms size is power-of-two

    span = datatype_span(dtype, count, &gap);
    inplacebuf_free = (char*) malloc(span + gap);
    if(NULL == inplacebuf_free) { return MPI_ERR_NO_MEM; }
    char* inplacebuf = inplacebuf_free + gap;

    if(MPI_IN_PLACE == sbuf) { ret = copy_buffer((char*)rbuf, inplacebuf, count, dtype); }
    else { ret = copy_buffer((char*)sbuf, inplacebuf, count, dtype); }
    if (ret != MPI_SUCCESS) { free(inplacebuf_free); return ret; }

    tmpsend = (char*) inplacebuf;
    tmprecv = (char*) rbuf;

    for(s = 0; s < steps; s++){
        dest = pi(rank, s, size);
        ret = sendrecv_func(tmpsend, count, dtype, dest, 0,
                            tmprecv, count, dtype, dest, 0,
                            comm, MPI_STATUS_IGNORE);
        if(MPI_SUCCESS != ret) { free(inplacebuf_free); MPI_Abort(comm, ret); }
        MPI_Reduce_local((char *) tmprecv, (char *) tmpsend, count, dtype, op);
    }
    
    if(tmpsend != rbuf) { ret = copy_buffer(tmpsend, (char*)rbuf, count, dtype); }
    free(inplacebuf_free);
    return MPI_SUCCESS;
}


// --- Main Function ---

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int COUNT = 1024 * 64;
    const int NUM_WARMUPS = 5;
    const int NUM_TIMED_RUNS = 20;
    
    if (!is_power_of_two(size)) {
        if (rank == 0) {
            fprintf(stderr, "ERROR: This benchmark only supports power-of-two process counts (e.g., 2, 4, 8, 16).\n");
        }
        MPI_Finalize();
        return 1;
    }
    
    size_t buf_size = sizeof(int) * COUNT;
    int *send_buf = (int*)malloc(buf_size);
    int *recv_buf_base = (int*)malloc(buf_size); 
    int *recv_buf_rec_dbl = (int*)malloc(buf_size); 
    int *recv_buf_bine = (int*)malloc(buf_size); 
    int *expected_buf = (int*)malloc(buf_size);
    
    if (!send_buf || !recv_buf_base || !recv_buf_rec_dbl || !recv_buf_bine || !expected_buf) {
        printf("Rank %d: Failed to allocate memory.\n", rank); MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (int i = 0; i < COUNT; i++) { send_buf[i] = rank + i; }
    for (int i = 0; i < COUNT; i++) { expected_buf[i] = (size*(size-1)/2) + (i*size); }

    double total_time_base = 0.0, total_time_rec_dbl = 0.0, total_time_bine = 0.0;
    double start_time;

    // --- 1. Baseline: Default MPI_Allreduce (NO Simulation) ---
    if (rank == 0) printf("Running Baseline: Default MPI_Allreduce (No Simulation)...\n");
    for (int i = 0; i < NUM_WARMUPS + NUM_TIMED_RUNS; i++) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (i >= NUM_WARMUPS) start_time = MPI_Wtime();
        MPI_Allreduce(send_buf, recv_buf_base, COUNT, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if (i >= NUM_WARMUPS) total_time_base += (MPI_Wtime() - start_time);
    }
    if (memcmp(recv_buf_base, expected_buf, buf_size) != 0) fprintf(stderr, "ERROR: Baseline MPI_Allreduce failed verification.\n");

    // --- 2. Simulated: Recursiveive Doubling (Our "Default" stand-in) ---
    if (rank == 0) printf("Running Simulated: Recursiveive Doubling...\n");
    for (int i = 0; i < NUM_WARMUPS + NUM_TIMED_RUNS; i++) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (i >= NUM_WARMUPS) start_time = MPI_Wtime();
        allreduce_recursiveive_doubling_sim(send_buf, recv_buf_rec_dbl, COUNT, MPI_INT, MPI_SUM, MPI_COMM_WORLD, Simulated_MPI_Sendrecv);
        if (i >= NUM_WARMUPS) total_time_rec_dbl += (MPI_Wtime() - start_time);
    }
    if (memcmp(recv_buf_rec_dbl, expected_buf, buf_size) != 0) fprintf(stderr, "ERROR: Recursiveive Doubling failed verification.\n");

    // --- 3. Simulated: allreduce_bine_sim ---
    if (rank == 0) printf("Running Simulated: Bine Allreduce...\n");
    for (int i = 0; i < NUM_WARMUPS + NUM_TIMED_RUNS; i++) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (i >= NUM_WARMUPS) start_time = MPI_Wtime();
        allreduce_bine_sim(send_buf, recv_buf_bine, COUNT, MPI_INT, MPI_SUM, MPI_COMM_WORLD, Simulated_MPI_Sendrecv);
        if (i >= NUM_WARMUPS) total_time_bine += (MPI_Wtime() - start_time);
    }
    if (memcmp(recv_buf_bine, expected_buf, buf_size) != 0) fprintf(stderr, "ERROR: allreduce_bine_sim failed verification.\n");


    // --- 4. Print Results ---
    if (rank == 0) {
        double avg_base = (total_time_base / NUM_TIMED_RUNS) * 1e6;
        double avg_rec_dbl = (total_time_rec_dbl / NUM_TIMED_RUNS) * 1e6;
        double avg_bine = (total_time_bine / NUM_TIMED_RUNS) * 1e6;

        printf("\n--- Simulation Results (%d processes, %d elements, %d groups, %dus global penalty) ---\n", 
               size, COUNT, NUM_GROUPS, GLOBAL_LINK_LATENCY_US);
        printf("Baseline (Real MPI_Allreduce): \t%.2f microseconds (avg) (No Simulation)\n", avg_base);
        printf("----------------------------------------------------------------------------\n");
        printf("Simulated Recursive Doubling: \t%.2f microseconds (avg) (Simulated)\n", avg_rec_dbl);
        printf("Simulated Bine Allreduce: \t%.2f microseconds (avg) (Simulated)\n", avg_bine);
        
        printf("\n--- VERDICT (Comparing Simulated Algorithms) ---\n");
        if (avg_bine < avg_rec_dbl) {
            printf("✅ Bine is %.2fx FASTER than 'Simulated Recursive Doubling'.\n", avg_rec_dbl / avg_bine);
        } else {
            printf("❌ Bine is %.2fx SLOWER than 'Simulated Recursive Doubling'.\n", avg_bine / avg_rec_dbl);
        }
    }

    free(send_buf); free(recv_buf_base); free(recv_buf_rec_dbl);
    free(recv_buf_bine); free(expected_buf);
    MPI_Finalize();
    return 0;
}