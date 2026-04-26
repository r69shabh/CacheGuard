/*
 * Flush+Reload proof-of-concept
 *
 * Demonstrates the cache-timing side channel:
 *   1. Flush a shared cache line with CLFLUSH
 *   2. Wait for a potential victim access
 *   3. Time a reload — fast = cache hit (victim accessed it)
 *
 * For research/educational use only.
 * Compile:  gcc -O0 -msse2 -o flush_reload flush_reload.c
 * Run:      ./flush_reload [threshold_cycles] [iterations]
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <x86intrin.h>

#define CACHE_LINE_SIZE 64
#define DEFAULT_THRESHOLD 150
#define DEFAULT_ITERATIONS 1000000

/* Read time-stamp counter */
static inline uint64_t rdtsc_begin(void) {
    uint32_t lo, hi;
    __asm__ __volatile__("mfence\n\t"
                         "lfence\n\t"
                         "rdtsc\n\t"
                         "lfence"
                         : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}

static inline uint64_t rdtsc_end(void) {
    uint32_t lo, hi;
    __asm__ __volatile__("rdtscp\n\t"
                         "lfence"
                         : "=a"(lo), "=d"(hi)
                         :
                         : "ecx");
    return ((uint64_t)hi << 32) | lo;
}

/* Flush cache line containing addr */
static inline void flush(const void *addr) {
    _mm_clflush(addr);
    _mm_mfence();
}

/* Time a memory access to addr, return cycles */
static inline uint64_t time_access(const void *addr) {
    uint64_t t0 = rdtsc_begin();
    (void)*(volatile char *)addr;
    uint64_t t1 = rdtsc_end();
    return t1 - t0;
}

int main(int argc, char *argv[]) {
    uint64_t threshold = DEFAULT_THRESHOLD;
    int iterations = DEFAULT_ITERATIONS;

    if (argc > 1) threshold = (uint64_t)atoi(argv[1]);
    if (argc > 2) iterations = atoi(argv[2]);

    /* Allocate a shared buffer (simulating a shared library mapping) */
    char *shared_buf = (char *)aligned_alloc(CACHE_LINE_SIZE, 4096);
    if (!shared_buf) { perror("aligned_alloc"); return 1; }
    memset(shared_buf, 0xAB, 4096);

    char *target = shared_buf + CACHE_LINE_SIZE;  /* target cache line */

    uint64_t hits = 0, misses = 0;
    fprintf(stderr, "[flush_reload] threshold=%lu iterations=%d\n", threshold, iterations);

    for (int i = 0; i < iterations; i++) {
        /* Step 1: flush target from cache */
        flush(target);

        /* Step 2: small delay — victim would access here in a real scenario */
        struct timespec ts = {.tv_sec = 0, .tv_nsec = 1};
        nanosleep(&ts, NULL);

        /* Step 3: time the reload */
        uint64_t cycles = time_access(target);

        if (cycles < threshold) {
            hits++;
            printf("HIT  cycles=%-5lu i=%d\n", cycles, i);
        } else {
            misses++;
        }

        if (i % 100000 == 0 && i > 0) {
            fprintf(stderr, "  [%d] hits=%lu misses=%lu hit_rate=%.2f%%\n",
                    i, hits, misses, 100.0 * hits / i);
        }
    }

    fprintf(stderr, "RESULT: hits=%lu misses=%lu hit_rate=%.2f%%\n",
            hits, misses, 100.0 * hits / iterations);
    free(shared_buf);
    return 0;
}
