/* DQN agent: online net, target net, batch updates, target sync. */
#ifndef SNAKE_DQN_H
#define SNAKE_DQN_H

#include "net.h"
#include "replay.h"

typedef struct {
    int state_dim;
    int action_count;
    int hidden;
    int device;
    int batch_size;
    float gamma;
    float lr;
    int double_dqn;
    float huber_delta; /* <=0 disables Huber clipping */
} DqnCfg;

typedef struct DQN DQN;

DQN *dqn_create(const DqnCfg *cfg, unsigned seed, char *err, size_t err_len);
void dqn_free(DQN *dqn);

Net *dqn_online(DQN *dqn);
Net *dqn_target(DQN *dqn);
const DqnCfg *dqn_cfg(const DQN *dqn);
int dqn_updates(const DQN *dqn);
float dqn_last_loss(const DQN *dqn);
void dqn_set_updates(DQN *dqn, int updates);

/* One gradient step: sample a batch, build TD targets, train. */
void dqn_update(DQN *dqn, Replay *replay);
/* Split form, so the shared replay lock can be released before the maths. */
void dqn_prepare_batch(DQN *dqn, Replay *replay);
void dqn_apply(DQN *dqn);
void dqn_sync_target(DQN *dqn);

/* Epsilon-greedy action for a state. */
int dqn_act(DQN *dqn, const float *state, float epsilon);
/* Greedy action from a raw Q vector. */
int dqn_argmax(const float *q, int n, Rng *rng);

#endif /* SNAKE_DQN_H */
