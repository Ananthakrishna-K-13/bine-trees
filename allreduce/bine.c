#include "utils.h"

int allreduce_bine(const void *send_buf, void *recv_buf, size_t count,
                   MPI_Datatype dtype, MPI_Op op, MPI_Comm comm){
    int size, rank, dest, steps, step, err = MPI_SUCCESS;
    int *r_count = NULL, *s_count = NULL, *r_index = NULL, *s_index = NULL;
    size_t w_size;
    uint32_t vrank, vdest;

    char *tmp_send = NULL, *tmp_recv = NULL;
    char *tmp_buf_raw = NULL, *tmp_buf;
    ptrdiff_t lb, extent, true_extent, gap = 0, buf_size;

    MPI_Comm_size(comm, &size);
    MPI_Comm_rank(comm, &rank);

    // Power of 2 check
    steps = log_2(size);
    if( !is_power_of_two(size) ) return MPI_ERR_ARG;

    MPI_Type_get_extent(dtype, &lb, &extent);
    MPI_Type_get_true_extent(dtype, &gap, &true_extent);
    buf_size = true_extent + extent * (count >> 1);
    tmp_buf_raw = (char *)malloc(buf_size);
    tmp_buf = tmp_buf_raw - gap;

    if(send_buf != MPI_IN_PLACE) {
        copy_buffer((char *)send_buf, (char *)recv_buf, count, dtype);
    }

    r_index = malloc(sizeof(*r_index) * steps);
    s_index = malloc(sizeof(*s_index) * steps);
    r_count = malloc(sizeof(*r_count) * steps);
    s_count = malloc(sizeof(*s_count) * steps);

    w_size = count;
    s_index[0] = r_index[0] = 0;
    
    // 1. Map Physical Rank to Virtual (Negabinary) Rank
    vrank = remap_rank((uint32_t) size, (uint32_t) rank);

    // --- Reduce-Scatter phase ---
    for(step = 0; step < steps; step++) {
        // 2. Calculate Virtual Destination (Standard Butterfly on Virtual Ranks)
        vdest = vrank ^ (1 << step);

        // 3. Map Virtual Destination back to Physical Rank for communication
        dest = (int)unmap_rank((uint32_t)size, vdest);

        // 4. Partition Data (Upper/Lower) based on Virtual Ranks
        if(vrank < vdest) {
            r_count[step] = w_size / 2;
            s_count[step] = w_size - r_count[step];
            s_index[step] = r_index[step] + r_count[step];
        } else {
            s_count[step] = w_size / 2;
            r_count[step] = w_size - s_count[step];
            r_index[step] = s_index[step] + s_count[step];
        }

        tmp_send = (char *)recv_buf + s_index[step] * extent;
        
        err = Managed_Sendrecv(tmp_send, s_count[step], dtype, dest, 0,
                               tmp_buf, r_count[step], dtype, dest, 0,
                               comm, MPI_STATUS_IGNORE);
        if(MPI_SUCCESS != err) goto cleanup_and_return;

        tmp_recv = (char *) recv_buf + r_index[step] * extent;
        MPI_Reduce_local(tmp_buf, tmp_recv, r_count[step], dtype, op);

        if(step + 1 < steps) {
            r_index[step + 1] = r_index[step];
            s_index[step + 1] = r_index[step];
            w_size = r_count[step];
        }
    }

    // --- Allgather phase ---
    for(step = steps - 1; step >= 0; step--) {
        // Same logic: Virtual XOR -> Physical Dest
        vdest = vrank ^ (1 << step);
        dest = (int)unmap_rank((uint32_t)size, vdest);

        tmp_send = (char *)recv_buf + r_index[step] * extent;
        tmp_recv = (char *)recv_buf + s_index[step] * extent;
        
        err = Managed_Sendrecv(tmp_send, r_count[step], dtype, dest, 0,
                               tmp_recv, s_count[step], dtype, dest, 0,
                               comm, MPI_STATUS_IGNORE);
        if(MPI_SUCCESS != err) goto cleanup_and_return;
    }

    cleanup_and_return:
    if(tmp_buf_raw) free(tmp_buf_raw);
    if(r_index) free(r_index);
    if(s_index) free(s_index);
    if(r_count) free(r_count);
    if(s_count) free(s_count);
    return err;
}