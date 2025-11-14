* alltoall gives better results than alreduce

To run allreduce code:
```
mpicc allreduce.c -o bine -lm
mpirun -np 16 ./bine
```

To run alltoall code:
```
mpicc alltoall.c -o bine -lm
mpirun -np 16 ./bine
```




