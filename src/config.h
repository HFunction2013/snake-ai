/* Run configuration shared by the CLI, the trainer and the checkpoint format. */
#ifndef SNAKE_CONFIG_H
#define SNAKE_CONFIG_H

#include "env.h"

#include "net.h"

#define SNAKE_PATH_MAX 260

typedef struct {
    EnvCfg env;

    int hidden;       /* width of both hidden layers */
    int device;       /* NetDevice: 0 cpu, 1 cuda */
    int workers;      /* parallel environment actors */
    long long episodes; /* stop after this many episodes, 0 = unlimited */
    long long max_steps; /* stop after this many environment steps, 0 = unlimited */
    int buffer_capacity;
    int batch_size;
    int min_replay;
    float gamma;
    float lr;
    float eps_start;
    float eps_end;
    int eps_decay_steps;
    int target_sync;
    int max_lag;       /* workers may not run further than this many steps ahead of learning */
    int train_every;     /* gradient updates per env step = train_every / train_every_den */
    int train_every_den;
    int double_dqn;
    float huber_delta;
    unsigned seed;

    /* Runtime-only knobs (still stored in checkpoints for reproducibility). */
    int visual;
    int fps;
    int save_every;      /* env steps between checkpoints, 0 = only on exit */
    int log_every;       /* episodes between CSV log rows, 0 = off */
    int quiet;
    int save_replay;
    int keep_checkpoints; /* keep numbered checkpoints instead of overwriting */
    int cli_width_set;    /* board size explicitly overridden on the command line */
    int cli_height_set;
    char save_path[SNAKE_PATH_MAX];
    char resume_path[SNAKE_PATH_MAX];
    char log_path[SNAKE_PATH_MAX];
} Config;

typedef struct {
    long long env_steps;
    long long episodes;
    long long updates;
    int best_score;
    float best_avg10; /* best 10-episode rolling average */
    float epsilon;
    unsigned rng_state;
} Stats;

void config_defaults(Config *cfg);
/* Linear epsilon decay driven by total environment steps. */
float config_epsilon(const Config *cfg, long long env_steps);
int config_train_every(const Config *cfg);

#endif /* SNAKE_CONFIG_H */
