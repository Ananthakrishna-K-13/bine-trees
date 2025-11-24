# Bine Trees: Topology-Aware MPI Collectives

This is a C implementation of the **Bine Trees** (Binomial Negabinary Trees) algorithm for MPI collective operations.

The goal of this project is to implement the algorithms described in the paper *"Bine Trees: Enhancing Collective Operations by Optimizing Communication Locality"* and benchmark them against standard MPI implementations and canonical algorithms (Pairwise/Rabenseifner).

## Overview

Modern supercomputer topologies (like Dragonfly or Fat-Tree) often suffer from congestion on "global links" (cables connecting different switches/groups). Standard binomial trees do not account for this physical layout and often send data across these slow links unnecessarily.

**Bine Trees** use a negabinary (base -2) mapping to determine communication partners. This naturally keeps more communication steps "local" within a group of nodes, reducing traffic on expensive global links.

### How the Simulation Works
Since we are running this on a standard cluster (or a single machine) without direct control over the physical switch fabric, this code **simulates network topology latency** in software.

* **Logic:** We define a `GROUP_SIZE`. If Rank A and Rank B are in different groups, a `usleep` penalty is applied to their communication.
* **Goal:** Demonstrate that Bine Trees perform fewer cross-group operations compared to standard algorithms.

## Project Structure

```text
.
├── allreduce/
│   ├── bine.c           # Bine Tree Allreduce implementation
│   ├── rabenseifner.c   # Canonical Rabenseifner algorithm
│   ├── standard.c       # Wrapper for MPI_Allreduce
│   ├── main.c           # Benchmark driver
│   └── utils.h          # Topology simulation & math helpers
└── alltoall/
    ├── bine.c           # Bine Tree Alltoall implementation
    ├── pairwise.c       # Canonical Pairwise Exchange
    ├── standard.c       # Wrapper for MPI_Alltoall
    ├── main.c           # Benchmark driver
    └── utils.h          # Topology simulation & math helpers
```

## Benchmark Results
We evaluated the implementation on a simulated topology with a global link latency penalty.

1. Alltoall Results

    In the Alltoall benchmark, the topology awareness of Bine trees provided a massive advantage over the standard Pairwise exchange.

    - Outcome: For Alltoall, we achieved an average of 66% improvement in execution time compared to the Pairwise algorithm when penalties were enabled.

    ![Alt Text](images/alltoall.png)

2. Allreduce Results

    In the Allreduce benchmark, the performance gap was tighter.

    - Outcome: For Allreduce, we could not achieve significant gains in this specific small-scale configuration. We managed an average of 1.2% improvement compared to Rabenseifner's algorithm.
    
    ![Alt Text](images/allreduce.png)


## Building and Running
You will need an MPI implementation installed (e.g., MPICH or OpenMPI) and a C compiler.

### Run Alltoall
This compares the Standard MPI Alltoall, the Pairwise exchange algorithm, and the Bine Tree implementation.

```
cd alltoall
mpicc main.c standard.c pairwise.c bine.c -o compare -lm

# Run with 4 processes (Must be a power of 2 for Bine)
mpirun -np 4 ./compare
```

### Run Allreduce
This compares Standard MPI Allreduce, Rabenseifner's algorithm, and the Bine Tree implementation.


```
cd allreduce
mpicc main.c standard.c rabenseifner.c bine.c -o compare -lm

# Run with 4 processes
mpirun -np 4 ./compare
```

### Configuration
You can tweak the simulation parameters in main.c to verify different topologies:

- g_group_size: How many ranks fit in a local switch.
- g_penalty_us: The latency penalty in microseconds for crossing a global link.
- DATA_COUNT: Size of the buffer to exchange.

## References
- Based on the paper Bine Trees: Enhancing Collective Operations by Optimizing Communication Locality (De Sensi et al., 2025).