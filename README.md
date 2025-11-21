To run alltoall code:
```
cd alltoall
mpicc main.c standard.c pairwise.c bine.c -o compare -lm
mpirun -np 8 ./compare
```




