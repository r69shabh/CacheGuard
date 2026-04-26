/*
 * Spectre v2 — Branch Target Injection
 *
 * Poisons the indirect branch predictor (BTB) to redirect speculative
 * execution to a chosen "gadget" in the victim's address space.
 * Simulates the BTB poisoning pattern that generates high branch-miss HPCs.
 *
 * Note: A full v2 exploit requires kernel gadgets and BTB manipulation
 * techniques (IBRS bypasses). This PoC demonstrates the HPC signature only.
 *
 * For research/educational use only.
 * Compile: gcc -O0 -msse2 -o spectre_v2 spectre_v2.c
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <x86intrin.h>

#define PROBE_SIZE   (256 * 4096)
#define TRAIN_ROUNDS 1000000

static uint8_t probe_array[PROBE_SIZE];

static inline uint64_t rdtsc_begin(void) {
    uint32_t lo, hi;
    __asm__ __volatile__("mfence\nlfence\nrdtsc\nlfence"
                         : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}

static inline uint64_t rdtsc_end(void) {
    uint32_t lo, hi;
    __asm__ __volatile__("rdtscp\nlfence" : "=a"(lo), "=d"(hi) :: "ecx");
    return ((uint64_t)hi << 32) | lo;
}

/* Indirect call target — simulates poisoned dispatch table */
typedef void (*dispatch_fn)(volatile uint8_t *);

static void gadget_a(volatile uint8_t *arr) { (void)arr[0]; }
static void gadget_b(volatile uint8_t *arr) { (void)arr[4096]; }
static void gadget_c(volatile uint8_t *arr) { (void)arr[8192]; }

static dispatch_fn gadgets[] = { gadget_a, gadget_b, gadget_c };

static uint64_t poison_btb(int rounds) {
    uint64_t branch_heavy_ops = 0;

    for (int i = 0; i < rounds; i++) {
        /* Train BTB with alternating indirect call targets */
        int idx = i % 3;
        _mm_clflush(&gadgets[idx]);
        _mm_mfence();
        gadgets[idx](probe_array);  /* indirect call — BTB records target */

        /* Inject mismatched target to cause branch mis-prediction */
        int wrong_idx = (idx + 1) % 3;
        gadgets[wrong_idx](probe_array);

        branch_heavy_ops++;
    }
    return branch_heavy_ops;
}

int main(int argc, char *argv[]) {
    int rounds = argc > 1 ? atoi(argv[1]) : TRAIN_ROUNDS;
    fprintf(stderr, "[spectre_v2] Poisoning BTB with %d rounds of indirect calls\n", rounds);
    memset(probe_array, 0, sizeof(probe_array));

    uint64_t t0 = rdtsc_begin();
    uint64_t ops = poison_btb(rounds);
    uint64_t t1 = rdtsc_end();

    double cycles_per_op = (double)(t1 - t0) / ops;
    fprintf(stderr, "[spectre_v2] Done. ops=%lu cycles/op=%.2f\n", ops, cycles_per_op);
    fprintf(stderr, "[spectre_v2] High branch-miss rate should be visible in perf stat\n");
    printf("btb_poison_ops=%lu total_cycles=%lu\n", ops, t1 - t0);
    return 0;
}
