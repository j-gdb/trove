Trove works by creating multiple size classes and serving memory requests based on those.
- Small requests (<= 2048 bytes) are rounded up to the nearest size class and are served memory from a per CPU free list of blocks. Each page is is cut into equal sized objects of one class
- Larger requests (> 2048 bytes) get whole pages for themselves from a global free list.

Each CPU maintains it's own heap. Other CPUs are allowed to free objects on remote CPUs, but ultimately the owner must manually free the memory.
Unlike hoard, we do not bound blowup, although for our purposes this is fine.
New to trove is the idea of warmup pages. We do not allocate large amounts of memory to short lives processes. Rather, we start off sharing pages between CPUs (still keeping each CPU on their own cache lines), and if this warmup region is refilled enough times, we switch to giving CPUs their own pages.
The only lock needed is for larger allocations. Otherwise, we use atomics so it is mostly lock free.

### Assumptions and Limitations
- Each thread is pinned to one CPU, and at most one thread runs on a CPU at a time. This is because our state is synchronized on a CPU basis.
- There are at most 8 CPUs. All other threads/CPUs go to CPU 0.
- Blowup is not bounded
- Memory is never actually returned to the OS. It remains in CPU free lists.
- Large blocks of memory that are "freed" are not coalesced.
