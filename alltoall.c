#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h> // for memcpy, memcmp
#include <limits.h> // for CHAR_BIT, UINT32_MAX
#include <stddef.h> // for ptrdiff_t
#include <stdint.h> // for uint32_t, int32_t
#include <assert.h> // for assert
#include <unistd.h> // for usleep()

/*
 * ==========================================================
 * SIMULATION PARAMETERS
 * ==========================================================
 */
#define NUM_GROUPS 4
#define GLOBAL_LINK_LATENCY_US 1000
/*
 * ==========================================================
 */


/*
 * BEGIN HELPER FUNCTIONS
 * (Minimal functions from libpico_utils.h)
 */

#define BINE_UNLIKELY(x) (x)

// --- Minimized Helper Functions ---
static int rhos[20] = {1, -1, 3, -5, 11, -21, 43, -85, 171, -341, 683, -1365, 2731, -5461, 10923, -21845, 43691, -87381, 174763, -349525};
static int smallest_negabinary[20] = {0, 0, -2, -2, -10, -10, -42, -42,-170, -170, -682, -682, -2730, -2730, -10922, -10922, -43690, -43690, -174762, -174762};
static int largest_negabinary[20] = {0, 1, 1, 5, 5, 21, 21, 85, 85, 341, 341, 1365, 1365, 5461, 5461, 21845, 21845, 87381, 87381, 349525};
static inline int mod(int a, int b){ int r = a % b; return r < 0 ? r + b : r; }
static inline int is_power_of_two(int v) { return v > 0 && (v & (v - 1)) == 0; }
static inline int log_2(int v) { if(v<=0) return -1; int l=0; if(!is_power_of_two(v)) l+=1; v>>=1; while(v) {l++; v>>=1;} return l;}
static inline int pi(int r, int s, int sz) { if(s>=20) MPI_Abort(MPI_COMM_WORLD,1); int d = (r&1)?(r-rhos[s]):(r+rhos[s]); d%=sz; return (d<0)?d+sz:d; }
static inline int copy_buffer(const void *s, void *r, size_t c, MPI_Datatype d) { int sz; MPI_Type_size(d, &sz); memcpy(r, s, c*sz); return MPI_SUCCESS; }
static inline ptrdiff_t datatype_span(MPI_Datatype d, size_t c, ptrdiff_t *g) { *g=0; if(c==0) return 0; MPI_Aint lb,ext,tlb,text; MPI_Type_get_extent(d,&lb,&ext); MPI_Type_get_true_extent(d,&tlb,&text); *g=tlb; return text+ext*(c-1); }
static inline int in_range(int x, uint32_t n) { if(n>=20) n=19; return x >= smallest_negabinary[n] && x <= largest_negabinary[n]; }
static inline uint32_t binary_to_negabinary(int32_t b) { return (0xAAAAAAAA + b) ^ 0xAAAAAAAA; }
static inline int32_t negabinary_to_binary(uint32_t neg) { const uint32_t mask = 0xAAAAAAAA; return (mask ^ neg) - mask; }
static inline uint32_t get_rank_negabinary_representation(uint32_t n, uint32_t r) { uint32_t a=UINT32_MAX, b=UINT32_MAX; size_t nb=log_2(n); if(r%2){ if(in_range(r,nb)) a=binary_to_negabinary(r); if(in_range(r-n,nb)) b=binary_to_negabinary(r-n); } else { if(in_range(-r,nb)) a=binary_to_negabinary(-r); if(in_range(-r+n,nb)) b=binary_to_negabinary(-r+n); } if(a==UINT32_MAX) return b; if(b==UINT32_MAX) return a; return (a&(0x80000000>>(32-nb))) ? a : b; }
static inline uint32_t reverse(uint32_t x) { x=((x>>1)&0x55555555u)|((x&0x55555555u)<<1); x=((x>>2)&0x33333333u)|((x&0x33333333u)<<2); x=((x>>4)&0x0f0f0f0fu)|((x&0x0f0f0f0fu)<<4); x=((x>>8)&0x00ff00ffu)|((x&0x00ff00ffu)<<8); return (x>>16)|(x<<16); }
static inline uint32_t remap_rank(uint32_t n, uint32_t r) { uint32_t rr=get_rank_negabinary_representation(n,r); rr^=(rr>>1); size_t nb=log_2(n); return reverse(rr)>>(32-nb); }
static inline uint32_t mersenne(int n) { return (1UL << (n + 1)) - 1; }
static inline int remap_distance_doubling(uint32_t num) { int r=0; while (num>0) { int k=31-__builtin_clz(num); r^=(0x1<<k); num^=mersenne(k); } return r; }

/*
 * ==========================================================
 * SIMULATION FUNCTIONS
 * ==========================================================
 */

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

/*
 * ==========================================================
 * ALGORITHMS (Modified for Simulation, Power-of-Two ONLY)
 * ==========================================================
 */

/**
 * @brief STAND-IN for default MPI: classic pairwise exchange.
 */
int alltoall_pairwise_sim(const void *sbuf, size_t scount, MPI_Datatype sdtype, 
                          void* rbuf, size_t rcount, MPI_Datatype rdtype, MPI_Comm comm,
                          SendRecv_Func sendrecv_func)
{
    int err = 0, rank, size, step, sendto, recvfrom;
    void * tmpsend, *tmprecv;
    ptrdiff_t lb, sext, rext;

    MPI_Comm_rank (comm, &rank);
    MPI_Comm_size (comm, &size);
    assert(is_power_of_two(size)); 

    MPI_Type_get_extent(sdtype, &lb, &sext);
    MPI_Type_get_extent(rdtype, &lb, &rext);

    for (step = 1; step < size + 1; step++) {
        sendto   = (rank + step) % size;
        recvfrom = (rank + size - step) % size;

        tmpsend = (char*)sbuf + (ptrdiff_t)sendto * sext * (ptrdiff_t)scount;
        tmprecv = (char*)rbuf + (ptrdiff_t)recvfrom * rext * (ptrdiff_t)rcount;

        err = sendrecv_func(tmpsend, scount, sdtype, sendto, 0,
                            tmprecv, rcount, rdtype, recvfrom, 0,
                            comm, MPI_STATUS_IGNORE);
        if (err != MPI_SUCCESS) { MPI_Abort(comm, err); }
    }
    return MPI_SUCCESS;
}

/**
 * @brief Bine Alltoall (Simulated)
 */
int alltoall_bine_sim(const void *sendbuf, size_t s_count, MPI_Datatype s_dtype,
                      void *recvbuf, size_t r_count, MPI_Datatype r_dtype, MPI_Comm comm,
                      SendRecv_Func sendrecv_func)
{
    assert(s_count == r_count);
    assert(s_dtype == r_dtype);
    int rank, size, dtsize, err = MPI_SUCCESS;
    int inverse_mask, mask = 0x1, block_first_mask;
    size_t num_resident_blocks, num_resident_blocks_next, min_block_s, max_block_s;
    size_t sbuf_size, tmpbuf_size, tmpbuf_size_real;
    char *tmpbuf = NULL;
    unsigned int *resident_block, *resident_block_next;
    
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    MPI_Type_size(s_dtype, &dtsize);
    assert(is_power_of_two(size)); 

    num_resident_blocks = size;
    num_resident_blocks_next = 0;
    sbuf_size = s_count * dtsize;
    tmpbuf_size = sbuf_size * size;
    tmpbuf_size_real = tmpbuf_size + sizeof(unsigned int) * size * 2;

    tmpbuf = (char *) malloc(tmpbuf_size_real);
    if(tmpbuf == NULL){ return MPI_ERR_NO_MEM; }
    resident_block = (unsigned int *) (tmpbuf + tmpbuf_size);
    resident_block_next = (unsigned int *) (tmpbuf + tmpbuf_size + sizeof(unsigned int) * size);

    for(size_t i = 0; i < size; i++){ resident_block[i] = i; }
    memcpy(tmpbuf, sendbuf, tmpbuf_size);

    // ******************************************************************
    // * THIS WAS THE BUG: It should be log_2(size) - 1
    // ******************************************************************
    inverse_mask = 0x1 << (int) (log_2(size) - 1);
    block_first_mask = ~(inverse_mask - 1);

    while(mask < size){
        int partner;
        int ntbn = negabinary_to_binary((mask << 1) -1);
        if(rank % 2 == 0){ partner = mod(rank + ntbn, size); } 
        else { partner = mod(rank - ntbn, size); }
        
        min_block_s = remap_rank(size, partner) & block_first_mask;
        max_block_s = min_block_s + inverse_mask - 1;

        size_t block_recvd_cnt = 0, block_send_cnt = 0;
        size_t offset_send = 0, offset_keep = 0;
        num_resident_blocks_next = 0;
        
        // This loop logic is from the paper's code, processing blocks
        // multiple times but only sending/receiving half.
        for(size_t i = 0; i < size; i++){
            unsigned int block = resident_block[i % num_resident_blocks];
            unsigned int remap_block = remap_rank(size, block);
            size_t offset = i * sbuf_size;

            if(remap_block >= min_block_s && remap_block <= max_block_s){
                memcpy((char*) recvbuf + offset_send, tmpbuf + offset, sbuf_size);
                offset_send += sbuf_size;
                block_send_cnt++;
            }else{
                if(offset != offset_keep){
                    memcpy(tmpbuf + offset_keep, tmpbuf + offset, sbuf_size);
                }
                offset_keep += sbuf_size;
                block_recvd_cnt++;
                resident_block_next[num_resident_blocks_next] = block;
                num_resident_blocks_next++;
            }
        }
        
        // This is the assertion that was failing
        assert(block_recvd_cnt == size/2);
        assert(block_send_cnt == size/2);
        
        num_resident_blocks /= 2;

        err = sendrecv_func((char*) recvbuf, s_count * block_send_cnt, s_dtype, partner, 0,
                            tmpbuf + (size / 2) * sbuf_size, s_count * block_send_cnt, s_dtype, partner, 0, 
                            comm, MPI_STATUS_IGNORE);
        if(err != MPI_SUCCESS) { free(tmpbuf); MPI_Abort(comm, err); }

        memcpy(resident_block, resident_block_next, sizeof(unsigned int) * num_resident_blocks);
        mask <<= 1;
        inverse_mask >>= 1;
        block_first_mask >>= 1;
    }

    for(size_t i = 0; i < size; i++){
        int rotated_i = 0;
        if((rank % 2) == 0){ rotated_i = mod(i - rank, size); } 
        else { rotated_i = mod(rank - i, size); }
        
        int repr = 0;
        if(in_range(rotated_i, log_2(size))){ repr = binary_to_negabinary(rotated_i); }
        else{ repr = binary_to_negabinary(rotated_i - size); }
        
        int index = remap_distance_doubling(repr);
        size_t offset_src = index * sbuf_size;
        size_t offset_dst = i * sbuf_size;
        memcpy((char*) recvbuf + offset_dst, tmpbuf + offset_src, sbuf_size);
    }

    free(tmpbuf);
    return MPI_SUCCESS;
}


/*
 * ==========================================================
 * Main function to drive the test.
 * ==========================================================
 */
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int COUNT = 1024 * 4; 
    const int NUM_WARMUPS = 5;
    const int NUM_TIMED_RUNS = 20;
    
    if (!is_power_of_two(size)) {
        if (rank == 0) {
            fprintf(stderr, "ERROR: This benchmark only supports power-of-two process counts (e.g., 2, 4, 8, 16).\n");
        }
        MPI_Finalize();
        return 1;
    }
    
    size_t total_count = (size_t)COUNT * size;
    size_t buf_size = sizeof(int) * total_count;
    
    int *send_buf = (int*)malloc(buf_size);
    int *recv_buf_base = (int*)malloc(buf_size); 
    int *recv_buf_pairwise = (int*)malloc(buf_size); 
    int *recv_buf_bine = (int*)malloc(buf_size); 
    int *expected_buf = (int*)malloc(buf_size);
    
    if (!send_buf || !recv_buf_base || !recv_buf_pairwise || !recv_buf_bine || !expected_buf) {
        printf("Rank %d: Failed to allocate memory.\n", rank); MPI_Abort(MPI_COMM_WORLD, 1);
    }

    for (int j = 0; j < size; j++) {
        for (int i = 0; i < COUNT; i++) {
            send_buf[j * COUNT + i] = (rank * 1000) + j;
        }
    }
    
    for (int j = 0; j < size; j++) {
        for (int i = 0; i < COUNT; i++) {
            expected_buf[j * COUNT + i] = (j * 1000) + rank;
        }
    }

    double total_time_base = 0.0, total_time_pairwise = 0.0, total_time_bine = 0.0;
    double start_time;

    if (rank == 0) printf("Running Baseline: Default MPI_Alltoall (No Simulation)...\n");
    for (int i = 0; i < NUM_WARMUPS + NUM_TIMED_RUNS; i++) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (i >= NUM_WARMUPS) start_time = MPI_Wtime();
        MPI_Alltoall(send_buf, COUNT, MPI_INT, recv_buf_base, COUNT, MPI_INT, MPI_COMM_WORLD);
        if (i >= NUM_WARMUPS) total_time_base += (MPI_Wtime() - start_time);
    }
    if (memcmp(recv_buf_base, expected_buf, buf_size) != 0) fprintf(stderr, "ERROR: Baseline MPI_Alltoall failed verification.\n");

    if (rank == 0) printf("Running Simulated: Pairwise Exchange...\n");
    for (int i = 0; i < NUM_WARMUPS + NUM_TIMED_RUNS; i++) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (i >= NUM_WARMUPS) start_time = MPI_Wtime();
        alltoall_pairwise_sim(send_buf, COUNT, MPI_INT, recv_buf_pairwise, COUNT, MPI_INT, MPI_COMM_WORLD, Simulated_MPI_Sendrecv);
        if (i >= NUM_WARMUPS) total_time_pairwise += (MPI_Wtime() - start_time);
    }
    if (memcmp(recv_buf_pairwise, expected_buf, buf_size) != 0) fprintf(stderr, "ERROR: Pairwise Exchange failed verification.\n");

    if (rank == 0) printf("Running Simulated: Bine Alltoall...\n");
    for (int i = 0; i < NUM_WARMUPS + NUM_TIMED_RUNS; i++) {
        MPI_Barrier(MPI_COMM_WORLD);
        if (i >= NUM_WARMUPS) start_time = MPI_Wtime();
        alltoall_bine_sim(send_buf, COUNT, MPI_INT, recv_buf_bine, COUNT, MPI_INT, MPI_COMM_WORLD, Simulated_MPI_Sendrecv);
        if (i >= NUM_WARMUPS) total_time_bine += (MPI_Wtime() - start_time);
    }
    if (memcmp(recv_buf_bine, expected_buf, buf_size) != 0) fprintf(stderr, "ERROR: alltoall_bine_sim failed verification.\n");

    if (rank == 0) {
        double avg_base = (total_time_base / NUM_TIMED_RUNS) * 1e3; // in milliseconds
        double avg_pairwise = (total_time_pairwise / NUM_TIMED_RUNS) * 1e3; // in milliseconds
        double avg_bine = (total_time_bine / NUM_TIMED_RUNS) * 1e3; // in milliseconds

        printf("\n--- Simulation Results (%d processes, %d elements/process, %d groups, %dus global penalty) ---\n", 
               size, COUNT, NUM_GROUPS, GLOBAL_LINK_LATENCY_US);
        printf("Baseline (Real MPI_Alltoall): \t%.2f milliseconds (avg) (No Simulation)\n", avg_base);
        printf("----------------------------------------------------------------------------\n");
        printf("Simulated Pairwise Exchange: \t%.2f milliseconds (avg) (Simulated)\n", avg_pairwise);
        printf("Simulated Bine Alltoall: \t%.2f milliseconds (avg) (Simulated)\n", avg_bine);
        
        printf("\n--- VERDICT (Comparing Simulated Algorithms) ---\n");
        if (avg_bine < avg_pairwise) {
            printf("✅ Bine is %.2fx FASTER than 'Simulated Pairwise'.\n", avg_pairwise / avg_bine);
        } else {
            printf("❌ Bine is %.2fx SLOWER than 'Simulated Pairwise'.\n", avg_bine / avg_pairwise);
        }
    }

    free(send_buf); free(recv_buf_base); free(recv_buf_pairwise);
    free(recv_buf_bine); free(expected_buf);
    MPI_Finalize();
    return 0;
}