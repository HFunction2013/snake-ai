/* Binary checkpoint format for resumable training.
 *
 * Layout: header | config blob | online params | target params |
 *         Adam m | Adam v | replay (optional)
 */
#ifndef SNAKE_CKPT_H
#define SNAKE_CKPT_H

#include "config.h"
#include "dqn.h"
#include "replay.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t version;
    int32_t state_dim;
    int32_t hidden;
    int32_t action_count;
    int32_t param_count;
    int32_t has_replay;
    int32_t replay_capacity;
    int64_t env_steps;
    int64_t updates;
    int64_t episodes;
    int32_t best_score;
    float best_avg10;
    float epsilon;
    uint32_t seed;
    int32_t adam_t;
} CkptMeta;

/* Reads the header and the stored config, leaving the weights on disk. */
int ckpt_peek(const char *path, Config *cfg, CkptMeta *meta, char *err, size_t err_len);
/* Loads weights/optimizer (and optionally the replay buffer) into an agent that
 * was created with the same shape. */
int ckpt_load(const char *path, DQN *dqn, Replay *replay, Stats *st, int load_replay, char *err,
              size_t err_len);
int ckpt_save(const char *path, const Config *cfg, DQN *dqn, const Replay *replay, const Stats *st,
              int include_replay, char *err, size_t err_len);
int ckpt_check_shape(const CkptMeta *meta, DQN *dqn, char *err, size_t err_len);

#endif /* SNAKE_CKPT_H */
