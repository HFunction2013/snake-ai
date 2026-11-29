#include "dqn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct DQN {
    DqnCfg cfg;
    Net *online;
    Net *target;
    Rng rng;
    int updates;
    float last_loss;
    int batch_ready;

    float *states;
    float *next_states;
    float *rewards;
    float *targets;
    int *actions;
    int *dones;
    float *q_online_next;
    float *q_target_next;
    float *q_current;
};

DQN *dqn_create(const DqnCfg *cfg, unsigned seed, char *err, size_t err_len) {
    DQN *d = (DQN *)calloc(1, sizeof(DQN));
    if (!d) {
        if (err) snprintf(err, err_len, "out of memory");
        return NULL;
    }
    d->cfg = *cfg;
    if (d->cfg.batch_size < 1) d->cfg.batch_size = 1;

    d->online = net_create((NetDevice)d->cfg.device, d->cfg.state_dim, d->cfg.hidden,
                           d->cfg.action_count, seed, err, err_len);
    if (!d->online) {
        free(d);
        return NULL;
    }
    d->target = net_create((NetDevice)d->cfg.device, d->cfg.state_dim, d->cfg.hidden,
                           d->cfg.action_count, seed, err, err_len);
    if (!d->target) {
        dqn_free(d);
        return NULL;
    }
    net_copy(d->target, d->online);
    d->rng = rng_seed(seed ^ 0xA5A5A5A5u);

    int b = d->cfg.batch_size;
    size_t sd = (size_t)d->cfg.state_dim;
    size_t ad = (size_t)d->cfg.action_count;
    d->states = (float *)calloc((size_t)b * sd, sizeof(float));
    d->next_states = (float *)calloc((size_t)b * sd, sizeof(float));
    d->rewards = (float *)calloc((size_t)b, sizeof(float));
    d->targets = (float *)calloc((size_t)b, sizeof(float));
    d->actions = (int *)calloc((size_t)b, sizeof(int));
    d->dones = (int *)calloc((size_t)b, sizeof(int));
    d->q_online_next = (float *)calloc((size_t)b * ad, sizeof(float));
    d->q_target_next = (float *)calloc((size_t)b * ad, sizeof(float));
    d->q_current = (float *)calloc((size_t)b * ad, sizeof(float));
    if (!d->states || !d->next_states || !d->rewards || !d->targets || !d->actions || !d->dones ||
        !d->q_online_next || !d->q_target_next || !d->q_current) {
        if (err) snprintf(err, err_len, "out of memory");
        dqn_free(d);
        return NULL;
    }
    return d;
}

void dqn_free(DQN *d) {
    if (!d) return;
    net_destroy(d->online);
    net_destroy(d->target);
    free(d->states);
    free(d->next_states);
    free(d->rewards);
    free(d->targets);
    free(d->actions);
    free(d->dones);
    free(d->q_online_next);
    free(d->q_target_next);
    free(d->q_current);
    free(d);
}

Net *dqn_online(DQN *d) { return d->online; }
Net *dqn_target(DQN *d) { return d->target; }
const DqnCfg *dqn_cfg(const DQN *d) { return &d->cfg; }
int dqn_updates(const DQN *d) { return d->updates; }
float dqn_last_loss(const DQN *d) { return d->last_loss; }
void dqn_set_updates(DQN *d, int updates) { d->updates = updates; }

int dqn_argmax(const float *q, int n, Rng *rng) {
    int best = 0;
    float best_v = q[0];
    for (int i = 1; i < n; i++) {
        if (q[i] > best_v) {
            best_v = q[i];
            best = i;
        } else if (q[i] == best_v && rng && rng_uniform(rng) < 0.5f) {
            best = i;
        }
    }
    return best;
}

int dqn_act(DQN *d, const float *state, float epsilon) {
    if (epsilon > 0.0f && rng_uniform(&d->rng) < epsilon) {
        return rng_int(&d->rng, d->cfg.action_count);
    }
    float q[16];
    float *qp = q;
    if (d->cfg.action_count > 16) qp = (float *)malloc(sizeof(float) * (size_t)d->cfg.action_count);
    if (!qp) return 0;
    net_forward(d->online, state, qp);
    int a = dqn_argmax(qp, d->cfg.action_count, &d->rng);
    if (qp != q) free(qp);
    return a;
}

void dqn_sync_target(DQN *d) { net_copy(d->target, d->online); }

/* Copying the batch out of the replay buffer is the only part that has to run
 * under the shared-buffer lock; the arithmetic runs outside it. */
void dqn_prepare_batch(DQN *d, Replay *replay) {
    int b = d->cfg.batch_size;
    if (replay->count < b) {
        d->batch_ready = 0;
        return;
    }
    replay_sample(replay, &d->rng, b, d->states, d->actions, d->rewards, d->next_states, d->dones);
    d->batch_ready = 1;
}

void dqn_apply(DQN *d) {
    if (!d->batch_ready) return;
    d->batch_ready = 0;
    int b = d->cfg.batch_size;
    int ac = d->cfg.action_count;

    net_forward_batch(d->target, d->next_states, b, d->q_target_next);
    if (d->cfg.double_dqn) net_forward_batch(d->online, d->next_states, b, d->q_online_next);

    for (int i = 0; i < b; i++) {
        float *qtn = d->q_target_next + (size_t)i * ac;
        int best = d->cfg.double_dqn
                       ? dqn_argmax(d->q_online_next + (size_t)i * ac, ac, NULL)
                       : dqn_argmax(qtn, ac, NULL);
        float boot = d->dones[i] ? 0.0f : qtn[best];
        d->targets[i] = d->rewards[i] + d->cfg.gamma * boot;
    }

    /* The TD loss is only reported (not needed for the gradient), so refresh it
     * every fourth update to keep the training step cheap. */
    if ((d->updates & 3) == 0) {
        net_forward_batch(d->online, d->states, b, d->q_current);
        float loss_sum = 0.0f;
        for (int i = 0; i < b; i++) {
            float e = d->q_current[(size_t)i * ac + d->actions[i]] - d->targets[i];
            loss_sum += 0.5f * e * e;
        }
        d->last_loss = loss_sum / (float)b;
    }

    net_train_batch(d->online, d->states, d->actions, d->targets, b, d->cfg.lr, d->cfg.huber_delta);
    d->updates++;
}

void dqn_update(DQN *d, Replay *replay) {
    dqn_prepare_batch(d, replay);
    dqn_apply(d);
}
