#include "replay.h"

#include <stdlib.h>
#include <string.h>

Replay *replay_create(int capacity, int state_dim) {
    if (capacity < 1) capacity = 1;
    if (state_dim < 1) state_dim = 1;
    Replay *r = (Replay *)calloc(1, sizeof(Replay));
    if (!r) return NULL;
    r->capacity = capacity;
    r->state_dim = state_dim;
    size_t sd = (size_t)state_dim;
    r->states = (float *)calloc((size_t)capacity * sd, sizeof(float));
    r->next_states = (float *)calloc((size_t)capacity * sd, sizeof(float));
    r->rewards = (float *)calloc((size_t)capacity, sizeof(float));
    r->actions = (unsigned char *)calloc((size_t)capacity, 1);
    r->dones = (unsigned char *)calloc((size_t)capacity, 1);
    if (!r->states || !r->next_states || !r->rewards || !r->actions || !r->dones) {
        replay_free(r);
        return NULL;
    }
    return r;
}

void replay_free(Replay *r) {
    if (!r) return;
    free(r->states);
    free(r->next_states);
    free(r->rewards);
    free(r->actions);
    free(r->dones);
    free(r);
}

void replay_push(Replay *r, const float *state, int action, float reward, const float *next_state,
                 int done) {
    size_t off = (size_t)r->pos * (size_t)r->state_dim;
    memcpy(r->states + off, state, sizeof(float) * (size_t)r->state_dim);
    memcpy(r->next_states + off, next_state, sizeof(float) * (size_t)r->state_dim);
    r->rewards[r->pos] = reward;
    r->actions[r->pos] = (unsigned char)(action & 0x03);
    r->dones[r->pos] = (unsigned char)(done ? 1 : 0);
    r->pos = (r->pos + 1) % r->capacity;
    if (r->count < r->capacity) r->count++;
    r->pushed++;
}

void replay_sample(Replay *r, Rng *rng, int batch, float *states, int *actions, float *rewards,
                   float *next_states, int *dones) {
    size_t sd = (size_t)r->state_dim;
    for (int i = 0; i < batch; i++) {
        int j = rng_int(rng, r->count);
        memcpy(states + (size_t)i * sd, r->states + (size_t)j * sd, sizeof(float) * sd);
        memcpy(next_states + (size_t)i * sd, r->next_states + (size_t)j * sd, sizeof(float) * sd);
        actions[i] = (int)r->actions[j];
        rewards[i] = r->rewards[j];
        dones[i] = (int)r->dones[j];
    }
}

void replay_clear(Replay *r) {
    r->count = 0;
    r->pos = 0;
}
