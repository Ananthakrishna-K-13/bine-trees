#include "utils.h"

int allreduce_rabenseifner(const void *sbuf, void *rbuf, size_t count,
                           MPI_Datatype dtype, MPI_Op op, MPI_Comm comm)
{
    int *rindex = NULL, *rcount = NULL, *sindex = NULL, *scount = NULL;
    int size, rank;
    MPI_Comm_size(comm, &size);
    MPI_Comm_rank(comm, &rank);

    int steps = hibit(size, (int) (sizeof(size) * CHAR_BIT) - 1);
    if(-1 == steps) return MPI_ERR_ARG;
    int adjsize = 1 << steps;

    int err = MPI_SUCCESS;
    ptrdiff_t lb, extent, gap = 0;
    MPI_Type_get_extent(dtype, &lb, &extent);
    ptrdiff_t buf_size = datatype_span(dtype, count, &gap);

    char *tmp_buf = NULL;
    char *tmp_buf_raw = (char *)malloc(buf_size);
    if(NULL == tmp_buf_raw) return MPI_ERR_UNKNOWN;
    tmp_buf = tmp_buf_raw - gap;

    if(sbuf != MPI_IN_PLACE) {
        err = copy_buffer((char *)sbuf, (char *)rbuf, count, dtype);
        if(MPI_SUCCESS != err) { goto cleanup_and_return; }
    }

    int vrank, step, wsize;
    int nprocs_rem = size - adjsize;

    // Step 1: Reduce to Power of Two
    if(rank < 2 * nprocs_rem) {
        int count_lhalf = count / 2;
        int count_rhalf = count - count_lhalf;

        if(rank % 2 != 0) {
            // Odd
            err = Managed_Sendrecv(rbuf, count_lhalf, dtype, rank - 1, 0,
                                   (char *)tmp_buf + (ptrdiff_t)count_lhalf * extent,
                                   count_rhalf, dtype, rank - 1, 0, comm, MPI_STATUS_IGNORE);
            if(MPI_SUCCESS != err) goto cleanup_and_return;

            MPI_Reduce_local((char *)tmp_buf + (ptrdiff_t)count_lhalf * extent,
                             (char *)rbuf + count_lhalf * extent, count_rhalf, dtype, op);

            err = Managed_Send((char *)rbuf + (ptrdiff_t)count_lhalf * extent,
                               count_rhalf, dtype, rank - 1, 0, comm);
            if(MPI_SUCCESS != err) goto cleanup_and_return;
            vrank = -1;

        } else {
            // Even
            err = Managed_Sendrecv((char *)rbuf + (ptrdiff_t)count_lhalf * extent,
                                   count_rhalf, dtype, rank + 1, 0,
                                   tmp_buf, count_lhalf, dtype, rank + 1, 0, comm,
                                   MPI_STATUS_IGNORE);
            if(MPI_SUCCESS != err) goto cleanup_and_return;

            MPI_Reduce_local(tmp_buf, rbuf, count_lhalf, dtype, op);

            err = Managed_Recv((char *)rbuf + (ptrdiff_t)count_lhalf * extent,
                               count_rhalf, dtype, rank + 1, 0, comm, MPI_STATUS_IGNORE);
            if(MPI_SUCCESS != err) goto cleanup_and_return;
            vrank = rank / 2;
        }
    } else {
        vrank = rank - nprocs_rem;
    }

    // Step 2: Reduce-Scatter (Recursive Halving)
    rindex = malloc(sizeof(*rindex) * steps);
    sindex = malloc(sizeof(*sindex) * steps);
    rcount = malloc(sizeof(*rcount) * steps);
    scount = malloc(sizeof(*scount) * steps);
    
    if(vrank != -1) {
        step = 0;
        wsize = count;
        sindex[0] = rindex[0] = 0;

        for(int mask = 1; mask < adjsize; mask <<= 1) {
            int vdest = vrank ^ mask;
            int dest = (vdest < nprocs_rem) ? vdest * 2 : vdest + nprocs_rem;

            if(rank < dest) {
                rcount[step] = wsize / 2;
                scount[step] = wsize - rcount[step];
                sindex[step] = rindex[step] + rcount[step];
            } else {
                scount[step] = wsize / 2;
                rcount[step] = wsize - scount[step];
                rindex[step] = sindex[step] + scount[step];
            }

            err = Managed_Sendrecv((char *)rbuf + (ptrdiff_t)sindex[step] * extent,
                                   scount[step], dtype, dest, 0,
                                   (char *)tmp_buf + (ptrdiff_t)rindex[step] * extent,
                                   rcount[step], dtype, dest, 0, comm,
                                   MPI_STATUS_IGNORE);
            if(MPI_SUCCESS != err) goto cleanup_and_return;

            MPI_Reduce_local((char *)tmp_buf + (ptrdiff_t)rindex[step] * extent,
                             (char *)rbuf + (ptrdiff_t)rindex[step] * extent,
                             rcount[step], dtype, op);

            if(step + 1 < steps) {
                rindex[step + 1] = rindex[step];
                sindex[step + 1] = rindex[step];
                wsize = rcount[step];
                step++;
            }
        }

        // Step 3: Allgather (Recursive Doubling)
        step = steps - 1;
        for(int mask = adjsize >> 1; mask > 0; mask >>= 1) {
            int vdest = vrank ^ mask;
            int dest = (vdest < nprocs_rem) ? vdest * 2 : vdest + nprocs_rem;

            err = Managed_Sendrecv((char *)rbuf + (ptrdiff_t)rindex[step] * extent,
                                   rcount[step], dtype, dest, 0,
                                   (char *)rbuf + (ptrdiff_t)sindex[step] * extent,
                                   scount[step], dtype, dest, 0, comm, MPI_STATUS_IGNORE);
            if(MPI_SUCCESS != err) goto cleanup_and_return;
            step--;
        }
    }

    // Step 4: Restore non-power-of-two ranks
    if(rank < 2 * nprocs_rem) {
        if(rank % 2 != 0) {
            err = Managed_Recv(rbuf, count, dtype, rank - 1, 0, comm, MPI_STATUS_IGNORE);
        } else {
            err = Managed_Send(rbuf, count, dtype, rank + 1, 0, comm);
        }
    }

    cleanup_and_return:
    if(tmp_buf_raw) free(tmp_buf_raw);
    if(rindex) free(rindex);
    if(sindex) free(sindex);
    if(rcount) free(rcount);
    if(scount) free(scount);
    return err;
}