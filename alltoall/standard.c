#include "utils.h"

int alltoall_standard(const void *sbuf, size_t scount, MPI_Datatype sdtype, 
                      void* rbuf, size_t rcount, MPI_Datatype rdtype, MPI_Comm comm) {
    // We cannot easily inject delay inside the raw MPI_Alltoall without 
    // using PMPI or complex profiling tools. 
    // For the sake of this simulation, we assume the standard MPI implementation
    // is optimized but generic (oblivious to our simulated penalty).
    // However, strictly speaking, we can't slow down the internal wires of MPI_Alltoall here.
    // In a real test, the hardware provides the penalty. 
    
    return MPI_Alltoall(sbuf, (int)scount, sdtype, rbuf, (int)rcount, rdtype, comm);
}