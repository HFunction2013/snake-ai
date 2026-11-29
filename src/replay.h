/* Fixed-size ring buffer of transitions. Not thread safe by itself: the
 * trainer/worker shared instance is guarded by a mutex in train.c. */
#ifndef SNAKE_REPLAY_H
#define SNAKE_REPLAY_H

#include "rng.h"

typedef struct {
    int capacity;
    int count;
    int pos;
    int state_dim;
    float *states;
    float *next_states;
    float *rewards;
    unsigned char *actions;
    unsigned char *dones;
    unsigned long long pushed;
} Replay;

Replay *replay_create(int capacity, int state_dim);
void replay_free(Replay *r);
void replay_push(Replay *r, const float *state, int action, float reward, const float *next_state,
                 int done);
void replay_sample(Replay *r, Rng *rng, int batch, float *states, int *actions, float *rewards,
                   float *next_states, int *dones);
void replay_clear(Replay *r);

#endif /* SNAKE_REPLAY_H */
