#include "utils.h"

int allreduce_standard(const void *sbuf, void *rbuf, size_t count, MPI_Datatype dtype, MPI_Op op, MPI_Comm comm) {
    return MPI_Allreduce(sbuf, rbuf, (int)count, dtype, op, comm);
}