#include "utils.h"

int alltoall_pairwise(const void *sbuf, size_t scount, MPI_Datatype sdtype, 
                      void* rbuf, size_t rcount, MPI_Datatype rdtype, MPI_Comm comm)
{
  int line = -1, err = 0, rank, size, step, sendto, recvfrom;
  void * tmpsend, *tmprecv;
  ptrdiff_t lb, sext, rext;

  if (MPI_IN_PLACE == sbuf) return MPI_ERR_ARG;

  MPI_Comm_rank (comm, &rank);
  MPI_Comm_size (comm, &size);

  MPI_Type_get_extent(sdtype, &lb, &sext);
  MPI_Type_get_extent(rdtype, &lb, &rext);

  /* Perform pairwise exchange */
  for (step = 1; step < size + 1; step++) {
    sendto   = (rank + step) % size;
    recvfrom = (rank + size - step) % size;

    tmpsend = (char*)sbuf + (ptrdiff_t)sendto * sext * (ptrdiff_t)scount;
    tmprecv = (char*)rbuf + (ptrdiff_t)recvfrom * rext * (ptrdiff_t)rcount;

    // USE MANAGED SENDRECV TO SIMULATE PENALTY
    err = Managed_Sendrecv(tmpsend, (int)scount, sdtype, sendto, 0,
                           tmprecv, (int)rcount, rdtype, recvfrom, 0,
                           comm, MPI_STATUS_IGNORE);
                           
    if (err != MPI_SUCCESS) return err;
  }

  // Local Copy
  tmpsend = (char*)sbuf + (ptrdiff_t)rank * sext * (ptrdiff_t)scount;
  tmprecv = (char*)rbuf + (ptrdiff_t)rank * rext * (ptrdiff_t)rcount;
  MPI_Sendrecv_replace(tmprecv, (int)rcount, rdtype, rank, 0, rank, 0, comm, MPI_STATUS_IGNORE); // Mock copy
  memcpy(tmprecv, tmpsend, scount * sext);

  return MPI_SUCCESS;
}