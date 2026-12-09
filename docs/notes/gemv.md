# The GEMV and the thread pool

- **The harness comes first:** `ops::linear` → `ops::matvec_fast` (`src/ops/gemv.cpp`) is the one plug point. A test compares it to the naive `matvec`, and a bench times it on every decode weight shape next to Accelerate.
- **Integer data makes the test exact:** with small integers every product and partial sum is exact in fp32, in any order, so a fast kernel must match the naive one bit for bit. A tolerance on 3,584-long rows would hide a skipped tail element. A planted half-element error failed both tests.
- **Benchmark from DRAM, not cache:** a decode step streams 3 GB, so no weight is cached when its turn comes. A [512, 1024] matrix is 2 MiB and would sit in L2 if the bench reused it, so each benchmark cycles through 512 MiB of copies.
- **Baseline:** naive matvec reads 10 GB/s on every shape, from [16, 1024] (64 KiB) to lm_head (1 GB). That's 15% of one thread's 69 GB/s and 8% of all cores' 129.
- **Accelerate, one thread, 83 GB/s:** above our single-thread NEON read ceiling. Its loads likely go through the SME matrix unit. One core can pull more than NEON's ceiling, so the 1-thread ceiling is per load path, not per core.
- **Decode vs prefill stop being bit-identical** once matvec_fast and matmul sum in different orders. The prefill-then-decode test now allows fp32 noise (1e-4 of the largest logit, same argmax).
- **Accumulators, not just SIMD:** the win is independent dependency chains. 16 lanes of partial sums per row (4 vectors) let loads and fmas overlap, so the loop waits on memory instead of on the previous add: 10 → 63 GB/s on one thread, 91% of the read ceiling.
- **4 rows share x:** each x vector is loaded once and used for 4 rows. x is at most 14 KiB and sits in L1; w is the only thing that streams from DRAM.
- **Same order everywhere = deterministic:** the 4-row and 1-row paths sum a row in exactly the same order, and one thread owns each row, so the result is bit-identical for 1, 4 or 10 threads.
- **Threads: E cores add bandwidth.** 1 thread 63 GB/s, 4 threads 82 (exactly the P-core ceiling), 10 threads 124 on lm_head (96% of 129). Decode is memory-bound, so slow cores still help: they add outstanding loads.
- **Dynamic tasks for mixed cores:** rows are cut into ~4 tasks per thread and claimed from a shared counter, so P cores take more than E cores. A static even split would wait on the slowest E core.
- **Pool wake-up cost decides the design:** a condvar wake is 10-50 us, a mid-size GEMV is ~100 us. Workers spin for 2 ms after a job, so within a token a job starts in under a microsecond; they sleep only when idle.
- **Two pool bugs found by tests:** std::atomic::wait never woke with clang 21's libc++ headers on the system library (destructor hung in join), so sleeping uses a condvar. And workers that read their starting generation after a job was already published skipped it; only a test whose tasks block until two have started could see that.
- **Decode 3.1 → 24.9 tok/s** (30.8 at short context): 93 GB/s of weights per token, 72% of all-core. At this point the naive attention was the long-context bottleneck: 56% of a decode step at 8K.
