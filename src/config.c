#include "config.h"

#include <string.h>

void config_defaults(Config *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    env_cfg_default(&cfg->env, 20, 20);

    cfg->hidden = 128;
    cfg->device = (int)NET_DEVICE_CPU;
    cfg->workers = 4;
    cfg->episodes = 0;
    cfg->max_steps = 0;
    cfg->buffer_capacity = 100000;
    cfg->batch_size = 32;
    cfg->min_replay = 2000;
    cfg->gamma = 0.95f;
    cfg->lr = 1e-3f;
    cfg->eps_start = 1.0f;
    cfg->eps_end = 0.05f;
    cfg->eps_decay_steps = 200000;
    cfg->target_sync = 500;
    cfg->max_lag = 2000;
    cfg->train_every = 1;
    cfg->train_every_den = 1;
    cfg->double_dqn = 1;
    cfg->huber_delta = 1.0f;
    cfg->seed = 42;

    cfg->visual = 0;
    cfg->fps = 30;
    cfg->save_every = 200000;
    cfg->log_every = 100;
    cfg->quiet = 0;
    cfg->save_replay = 1;
    cfg->keep_checkpoints = 0;

    strcpy(cfg->save_path, "models/snake.dqn");
    cfg->resume_path[0] = '\0';
    cfg->log_path[0] = '\0';
}

float config_epsilon(const Config *cfg, long long env_steps) {
    if (cfg->eps_decay_steps <= 0) return cfg->eps_end;
    float frac = (float)((double)env_steps / (double)cfg->eps_decay_steps);
    if (frac > 1.0f) frac = 1.0f;
    return cfg->eps_start + (cfg->eps_end - cfg->eps_start) * frac;
}

int config_train_every(const Config *cfg) {
    if (cfg->train_every_den <= 0 || cfg->train_every <= 0) return 1;
    int ratio = cfg->train_every / cfg->train_every_den;
    return ratio < 1 ? 1 : ratio;
}
