#include "utils.h"

int alltoall_bine(const void *sendbuf, size_t s_count, MPI_Datatype s_dtype,
                   void *recvbuf, size_t r_count, MPI_Datatype r_dtype, MPI_Comm comm)
{
  int rank, size, dtsize, err = MPI_SUCCESS;
  int inverse_mask, mask = 0x1, block_first_mask;
  size_t num_resident_blocks, num_resident_blocks_next, min_block_s, max_block_s;
  size_t sbuf_size, tmpbuf_size, tmpbuf_size_real;
  char *tmpbuf = NULL;
  uint *resident_block, *resident_block_next;

  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  MPI_Type_size(s_dtype, &dtsize);

  // Ensure power of 2 for this implementation
  if ((size & (size - 1)) != 0) {
      if(rank==0) printf("Error: Bine implementation requires Power of 2 nodes.\n");
      return MPI_ERR_SIZE;
  }

  num_resident_blocks = size;
  num_resident_blocks_next = 0;
  sbuf_size = s_count * dtsize;
  tmpbuf_size = sbuf_size * size;
  tmpbuf_size_real = tmpbuf_size + sizeof(uint) * size + sizeof(uint) * size;

  tmpbuf = (char *) malloc(tmpbuf_size_real);
  if(tmpbuf == NULL) return MPI_ERR_NO_MEM;

  resident_block = (uint *) (tmpbuf + tmpbuf_size);
  resident_block_next = (uint *) (tmpbuf + tmpbuf_size + sizeof(uint) * size);

  for(size_t i = 0; i < size; i++){
    resident_block[i] = i;
  }

  memcpy(tmpbuf, sendbuf, tmpbuf_size);

  inverse_mask = 0x1 << (int) (log_2(size) - 1);
  block_first_mask = ~(inverse_mask - 1);

  while(mask < size){
    int partner;
    int ntbn = negabinary_to_binary((mask << 1) -1);
    
    if(rank % 2 == 0){
      partner = mod(rank + ntbn, size); 
    } else {
      partner = mod(rank - ntbn, size); 
    }
    
    min_block_s = remap_rank(size, partner) & block_first_mask;
    max_block_s = min_block_s + inverse_mask - 1;

    size_t block_recvd_cnt = 0, block_send_cnt = 0;
    size_t offset_send = 0, offset_keep = 0;
    num_resident_blocks_next = 0;
    
    for(size_t i = 0; i < size; i++){
      uint block = resident_block[i % num_resident_blocks];
      uint remap_block = remap_rank(size, block);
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
    
    num_resident_blocks /= 2;

    // USE MANAGED SENDRECV TO SIMULATE PENALTY
    // Bine logic sends contiguous chunks which is an advantage, 
    // but the partner selection minimizes global crossings.
    err = Managed_Sendrecv((char*) recvbuf, (int)(s_count * block_send_cnt), s_dtype, partner, 0,
                           tmpbuf + (size / 2) * sbuf_size, (int)(s_count * block_send_cnt), s_dtype, partner, 0, 
                           comm, MPI_STATUS_IGNORE);
    if(err != MPI_SUCCESS) { free(tmpbuf); return err; }

    memcpy(resident_block, resident_block_next, sizeof(uint) * num_resident_blocks);

    mask <<= 1;
    inverse_mask >>= 1;
    block_first_mask >>= 1;
  }

  // Final Permutation
  for(size_t i = 0; i < size; i++){
    int rotated_i = 0;
    if((rank % 2) == 0){
      rotated_i = mod(i - rank, size);
    } else {
      rotated_i = mod(rank - i, size);
    }
    int repr = 0;
    if(in_range(rotated_i, log_2(size))){
      repr = binary_to_negabinary(rotated_i);
    }else{
      repr = binary_to_negabinary(rotated_i - size);
    }
    int index = remap_distance_doubling(repr);

    size_t offset_src = index * sbuf_size;
    size_t offset_dst = i * sbuf_size;
    memcpy((char*) recvbuf + offset_dst, tmpbuf + offset_src, sbuf_size);
  }

  free(tmpbuf);
  return MPI_SUCCESS;
}