/* snake-ai: DQN snake trainer with a terminal UI, resumable checkpoints and
 * optional CUDA. Subcommands: train, play, bench, info, selftest. */
#include "ckpt.h"
#include "config.h"
#include "dqn.h"
#include "env.h"
#include "net.h"
#include "play.h"
#include "port.h"
#include "rng.h"
#include "train.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *USAGE =
    "snake-ai - deep Q-learning snake trainer\n"
    "\n"
    "usage:\n"
    "  snake-ai train [options]\n"
    "  snake-ai play  --model <file> [--fps 30] [--episodes 1] [--visual]\n"
    "  snake-ai human [--width 12 --height 12]   (steer with w/a/s/d)\n"
    "  snake-ai bench [--device cpu|cuda] [--batch 32]\n"
    "  snake-ai info  --model <file>\n"
    "  snake-ai selftest [--device cuda]\n"
    "\n"
    "training options:\n"
    "  --width N --height N        board size (default 20x20)\n"
    "  --max-steps N               per-episode step cap (default 4*area)\n"
    "  --hidden N                  hidden layer width (default 128)\n"
    "  --workers N                 parallel environment actors (default 4)\n"
    "  --episodes N                stop after N episodes (0 = unlimited)\n"
    "  --steps N                   stop after N environment steps (0 = unlimited)\n"
    "  --buffer N                  replay capacity (default 100000)\n"
    "  --batch N                   gradient batch size (default 32)\n"
    "  --min-replay N              transitions required before learning (default 2000)\n"
    "  --gamma F --lr F            discount and learning rate\n"
    "  --eps-start F --eps-end F --eps-decay N\n"
    "  --target-sync N             gradient steps between target-net copies\n"
    "  --max-lag N                 how many env steps workers may run ahead of learning (0 = off)\n"
    "  --train-every N --train-every-den M   updates per env step = N/M (default 1/1)\n"
    "  --double-dqn 0|1            double DQN targets (default 1)\n"
    "  --huber F                   Huber clip for TD error, 0 = MSE (default 1.0)\n"
    "  --reward-profile NAME       sparse | shaped | survival | custom\n"
    "  --reward-food F --reward-death F --reward-step F --reward-closer F --reward-space F --reward-win F\n"
    "  --seed N                    RNG seed\n"
    "  --device cpu|cuda           compute backend (cuda needs CUDA=1 build)\n"
    "  --visual                    render the game while training (1 worker)\n"
    "  --fps N                     render rate in visual mode (0 = unthrottled)\n"
    "  --save PATH                 checkpoint path (default models/snake.dqn)\n"
    "  --save-every N              checkpoint every N env steps (0 = only at exit)\n"
    "  --save-replay 0|1           store the replay buffer inside checkpoints\n"
    "  --resume PATH               continue from a checkpoint\n"
    "  --log PATH                  write episode statistics as CSV\n"
    "  --quiet                     no banner, no live HUD\n";

static const char *arg_value(int argc, char **argv, int *i) {
    if (*i + 1 >= argc) {
        fprintf(stderr, "error: %s needs a value\n", argv[*i]);
        exit(2);
    }
    return argv[++(*i)];
}

static int parse_on_off(const char *s) {
    if (!strcmp(s, "1") || !strcmp(s, "on") || !strcmp(s, "true") || !strcmp(s, "yes")) return 1;
    if (!strcmp(s, "0") || !strcmp(s, "off") || !strcmp(s, "false") || !strcmp(s, "no")) return 0;
    return atoi(s) != 0;
}

static void apply_reward_profile(Config *cfg, const char *name) {
    if (!strcmp(name, "sparse")) {
        cfg->env.reward_food = 1.0f;
        cfg->env.reward_death = -1.0f;
        cfg->env.reward_step = 0.0f;
        cfg->env.reward_closer = 0.0f;
        cfg->env.reward_space = 0.0f;
        cfg->env.reward_win = 2.0f;
    } else if (!strcmp(name, "shaped")) {
        env_cfg_default(&cfg->env, cfg->env.width, cfg->env.height);
        cfg->env.max_episode_steps = 0;
    } else if (!strcmp(name, "survival")) {
        cfg->env.reward_food = 10.0f;
        cfg->env.reward_death = -5.0f;
        cfg->env.reward_step = 0.005f;
        cfg->env.reward_closer = 0.1f;
        cfg->env.reward_space = 0.0f;
        cfg->env.reward_win = 20.0f;
    } else if (!strcmp(name, "custom")) {
        /* keep whatever was set explicitly */
    } else {
        fprintf(stderr, "error: unknown reward profile '%s'\n", name);
        exit(2);
    }
}

static void parse_common(int argc, char **argv, Config *cfg, int start) {
    for (int i = start; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--width")) {
            cfg->env.width = atoi(arg_value(argc, argv, &i));
            cfg->cli_width_set = 1;
        } else if (!strcmp(a, "--height")) {
            cfg->env.height = atoi(arg_value(argc, argv, &i));
            cfg->cli_height_set = 1;
        } else if (!strcmp(a, "--max-steps")) cfg->env.max_episode_steps = atoi(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--hidden")) cfg->hidden = atoi(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--workers")) cfg->workers = atoi(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--episodes")) cfg->episodes = atoll(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--steps")) cfg->max_steps = atoll(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--buffer")) cfg->buffer_capacity = atoi(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--batch")) cfg->batch_size = atoi(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--min-replay")) cfg->min_replay = atoi(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--gamma")) cfg->gamma = (float)atof(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--lr")) cfg->lr = (float)atof(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--eps-start")) cfg->eps_start = (float)atof(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--eps-end")) cfg->eps_end = (float)atof(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--eps-decay")) cfg->eps_decay_steps = atoi(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--target-sync")) cfg->target_sync = atoi(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--max-lag")) cfg->max_lag = atoi(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--train-every")) cfg->train_every = atoi(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--train-every-den"))
            cfg->train_every_den = atoi(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--double-dqn"))
            cfg->double_dqn = parse_on_off(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--huber")) cfg->huber_delta = (float)atof(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--reward-profile")) apply_reward_profile(cfg, arg_value(argc, argv, &i));
        else if (!strcmp(a, "--reward-food")) cfg->env.reward_food = (float)atof(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--reward-death")) cfg->env.reward_death = (float)atof(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--reward-step")) cfg->env.reward_step = (float)atof(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--reward-closer"))
            cfg->env.reward_closer = (float)atof(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--reward-space"))
            cfg->env.reward_space = (float)atof(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--reward-win")) cfg->env.reward_win = (float)atof(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--seed")) cfg->seed = (unsigned)strtoul(arg_value(argc, argv, &i), NULL, 10);
        else if (!strcmp(a, "--device")) {
            const char *v = arg_value(argc, argv, &i);
            if (!strcmp(v, "cpu")) cfg->device = (int)NET_DEVICE_CPU;
            else if (!strcmp(v, "cuda")) cfg->device = (int)NET_DEVICE_CUDA;
            else {
                fprintf(stderr, "error: unknown device '%s'\n", v);
                exit(2);
            }
        } else if (!strcmp(a, "--visual")) cfg->visual = 1;
        else if (!strcmp(a, "--headless")) cfg->visual = 0;
        else if (!strcmp(a, "--fps")) cfg->fps = atoi(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--save")) snprintf(cfg->save_path, SNAKE_PATH_MAX, "%s", arg_value(argc, argv, &i));
        else if (!strcmp(a, "--save-every")) cfg->save_every = atoi(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--save-replay")) cfg->save_replay = parse_on_off(arg_value(argc, argv, &i));
        else if (!strcmp(a, "--keep-checkpoints")) cfg->keep_checkpoints = 1;
        else if (!strcmp(a, "--resume")) snprintf(cfg->resume_path, SNAKE_PATH_MAX, "%s", arg_value(argc, argv, &i));
        else if (!strcmp(a, "--model")) snprintf(cfg->resume_path, SNAKE_PATH_MAX, "%s", arg_value(argc, argv, &i));
        else if (!strcmp(a, "--log")) snprintf(cfg->log_path, SNAKE_PATH_MAX, "%s", arg_value(argc, argv, &i));
        else if (!strcmp(a, "--quiet")) cfg->quiet = 1;
        else {
            fprintf(stderr, "error: unknown option '%s'\n\n%s", a, USAGE);
            exit(2);
        }
    }
}

static int run_info(const Config *cfg) {
    Config stored;
    CkptMeta meta;
    char err[256] = {0};
    if (!cfg->resume_path[0]) {
        fprintf(stderr, "error: info needs --model <file>\n");
        return 2;
    }
    if (ckpt_peek(cfg->resume_path, &stored, &meta, err, sizeof(err)) != 0) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    printf("checkpoint : %s\n", cfg->resume_path);
    printf("format     : v%d\n", (int)meta.version);
    printf("network    : %d-%d-%d-%d (%d params)\n", meta.state_dim, meta.hidden, meta.hidden,
           meta.action_count, (int)meta.param_count);
    printf("board      : %dx%d\n", stored.env.width, stored.env.height);
    printf("trained    : %lld env steps, %lld updates, %lld episodes\n", (long long)meta.env_steps,
           (long long)meta.updates, (long long)meta.episodes);
    printf("best score : %d (best 10-ep average %.2f)\n", (int)meta.best_score,
           (double)meta.best_avg10);
    printf("epsilon    : %.3f\n", (double)meta.epsilon);
    printf("replay     : %s", meta.has_replay ? "embedded" : "not stored");
    if (meta.has_replay) printf(" (%d slots)", (int)meta.replay_capacity);
    printf("\n");
    printf("training   : batch %d, gamma %.3f, lr %.4g, double-dqn %s, huber %.2f\n",
           stored.batch_size, (double)stored.gamma, (double)stored.lr,
           stored.double_dqn ? "on" : "off", (double)stored.huber_delta);
    printf("rewards    : food %+.2f death %+.2f step %+.3f closer %+.2f space %+.2f\n",
           (double)stored.env.reward_food, (double)stored.env.reward_death,
           (double)stored.env.reward_step, (double)stored.env.reward_closer,
           (double)stored.env.reward_space);
    return 0;
}

static int run_bench(Config *cfg) {
    char err[256] = {0};
    int batch = cfg->batch_size > 0 ? cfg->batch_size : 32;
    int iters = 200;
    Net *net = net_create((NetDevice)cfg->device, STATE_DIM, cfg->hidden, ACTION_COUNT, cfg->seed,
                          err, sizeof(err));
    if (!net) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    float *states = (float *)malloc(sizeof(float) * STATE_DIM * (size_t)batch);
    float *next_states = (float *)malloc(sizeof(float) * STATE_DIM * (size_t)batch);
    float *targets = (float *)malloc(sizeof(float) * (size_t)batch);
    int *actions = (int *)malloc(sizeof(int) * (size_t)batch);
    Rng rng = rng_seed(cfg->seed);
    for (int i = 0; i < batch; i++) {
        for (int k = 0; k < STATE_DIM; k++) {
            states[i * STATE_DIM + k] = rng_uniform(&rng);
            next_states[i * STATE_DIM + k] = rng_uniform(&rng);
        }
        actions[i] = rng_int(&rng, ACTION_COUNT);
        targets[i] = rng_uniform(&rng);
    }

    for (int i = 0; i < 10; i++)
        net_train_batch(net, states, actions, targets, batch, cfg->lr, cfg->huber_delta);
    double t0 = port_now_seconds();
    for (int i = 0; i < iters; i++)
        net_train_batch(net, states, actions, targets, batch, cfg->lr, cfg->huber_delta);
    double dt = port_now_seconds() - t0;
    printf("device %-4s hidden %d batch %d\n", net_device_name(net), cfg->hidden, batch);
    printf("  %d update steps in %.3f s -> %.1f updates/s\n", iters, dt, (double)iters / dt);
    printf("  nominal %.0f env steps/s at 1 update per step\n", (double)iters / dt);

    double tf = port_now_seconds();
    float *q = (float *)malloc(sizeof(float) * ACTION_COUNT * (size_t)batch);
    for (int i = 0; i < 200; i++) net_forward_batch(net, next_states, batch, q);
    double dtf = port_now_seconds() - tf;
    printf("  forward: %.0f batch-forwards/s (batch %d)\n", 200.0 / dtf, batch);

    free(states);
    free(next_states);
    free(targets);
    free(actions);
    free(q);
    net_destroy(net);
    return 0;
}

static int run_selftest(const Config *cfg) {
    int hidden = cfg->hidden > 0 ? cfg->hidden : 64;
    int batch = 8;
    char err[256] = {0};
    Net *cpu = net_create(NET_DEVICE_CPU, STATE_DIM, hidden, ACTION_COUNT, 1234, err, sizeof(err));
    if (!cpu) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    printf("cpu backend: ok (%d params)\n", net_param_count(cpu));

    if (cfg->device == (int)NET_DEVICE_CUDA) {
        Net *cuda = net_create(NET_DEVICE_CUDA, STATE_DIM, hidden, ACTION_COUNT, 1234, err,
                               sizeof(err));
        if (!cuda) {
            fprintf(stderr, "error: %s\n", err);
            net_destroy(cpu);
            return 1;
        }
        Rng rng = rng_seed(7);
        float *states = (float *)malloc(sizeof(float) * STATE_DIM * batch);
        float *q_cpu = (float *)malloc(sizeof(float) * ACTION_COUNT * batch);
        float *q_gpu = (float *)malloc(sizeof(float) * ACTION_COUNT * batch);
        for (int i = 0; i < batch * STATE_DIM; i++) states[i] = rng_uniform(&rng);
        net_forward_batch(cpu, states, batch, q_cpu);
        net_forward_batch(cuda, states, batch, q_gpu);
        float max_diff = 0.0f;
        for (int i = 0; i < batch * ACTION_COUNT; i++) {
            float d = fabsf(q_cpu[i] - q_gpu[i]);
            if (d > max_diff) max_diff = d;
        }
        printf("cuda forward vs cpu: max abs diff %.6f\n", (double)max_diff);

        int actions[8];
        float targets[8];
        for (int i = 0; i < batch; i++) {
            actions[i] = rng_int(&rng, ACTION_COUNT);
            targets[i] = q_cpu[i * ACTION_COUNT + actions[i]] + 0.5f;
        }
        net_train_batch(cpu, states, actions, targets, batch, 1e-3f, 1.0f);
        net_train_batch(cuda, states, actions, targets, batch, 1e-3f, 1.0f);
        float *pc = (float *)malloc(sizeof(float) * (size_t)net_param_count(cpu));
        float *pg = (float *)malloc(sizeof(float) * (size_t)net_param_count(cpu));
        net_get_params(cpu, pc);
        net_get_params(cuda, pg);
        float max_pdiff = 0.0f;
        for (int i = 0; i < net_param_count(cpu); i++) {
            float d = fabsf(pc[i] - pg[i]);
            if (d > max_pdiff) max_pdiff = d;
        }
        printf("cuda one Adam step vs cpu: max abs param diff %.6f\n", (double)max_pdiff);
        printf("%s\n", (max_diff < 1e-3f && max_pdiff < 1e-4f) ? "CUDA backend matches the CPU reference"
                                                              : "CUDA backend MISMATCH");
        free(states);
        free(q_cpu);
        free(q_gpu);
        free(pc);
        free(pg);
        net_destroy(cuda);
    }
    net_destroy(cpu);
    return 0;
}

int main(int argc, char **argv) {
    Config cfg;
    config_defaults(&cfg);
    const char *cmd = argc > 1 ? argv[1] : "help";

    if (!strcmp(cmd, "help") || !strcmp(cmd, "-h") || !strcmp(cmd, "--help") || !strcmp(cmd, "-?")) {
        printf("%s", USAGE);
        return 0;
    }

    if (!strcmp(cmd, "train")) {
        parse_common(argc, argv, &cfg, 2);
        port_install_sigint();
        return train_run(&cfg);
    }
    if (!strcmp(cmd, "play")) {
        parse_common(argc, argv, &cfg, 2);
        port_install_sigint();
        return play_run(&cfg);
    }
    if (!strcmp(cmd, "human")) {
        parse_common(argc, argv, &cfg, 2);
        port_install_sigint();
        return human_run(&cfg);
    }
    if (!strcmp(cmd, "info")) {
        parse_common(argc, argv, &cfg, 2);
        return run_info(&cfg);
    }
    if (!strcmp(cmd, "bench")) {
        parse_common(argc, argv, &cfg, 2);
        return run_bench(&cfg);
    }
    if (!strcmp(cmd, "selftest")) {
        parse_common(argc, argv, &cfg, 2);
        return run_selftest(&cfg);
    }

    fprintf(stderr, "error: unknown command '%s'\n\n%s", cmd, USAGE);
    return 2;
}
