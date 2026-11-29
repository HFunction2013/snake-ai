/* Tiny xorshift32 RNG so every subsystem is reproducible from one seed. */
#ifndef SNAKE_RNG_H
#define SNAKE_RNG_H

#include <stdint.h>

typedef uint32_t Rng;

static inline Rng rng_seed(uint32_t seed) {
    /* Zero is a fixed point of xorshift, so fold it away. */
    return seed ? seed : 0x9E3779B9u;
}

static inline uint32_t rng_next(Rng *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

/* Uniform in [0,1). */
static inline float rng_uniform(Rng *s) {
    return (float)(rng_next(s) >> 8) / 16777216.0f;
}

/* Uniform integer in [0,n). */
static inline int rng_int(Rng *s, int n) {
    return (int)(rng_next(s) % (uint32_t)n);
}

#endif /* SNAKE_RNG_H */
