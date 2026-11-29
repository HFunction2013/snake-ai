#include "train.h"

#include "ckpt.h"
#include "dqn.h"
#include "env.h"
#include "port.h"
#include "replay.h"
#include "render.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EP_RING 512
#define RECENT 64

typedef struct {
    int score;
    int steps;
    int reason;
} EpRec;

typedef struct Shared Shared;
typedef struct Worker Worker;

struct Shared {
    Config cfg;
    DQN *dqn;
    Replay *replay;
    PortMutex *replay_mu;
    PortMutex *policy_mu;
    PortMutex *stats_mu;
    volatile int stop;
    int generation;
    long long episode_limit; /* 0 = unlimited */
    long long max_lag;       /* worker steps allowed ahead of learning, 0 = unlimited */
    long long trained_steps; /* steps the learner has caught up with (approx) */
    volatile int learning_started; /* back-pressure is meaningless before the first update */
    long long warmup_cap;    /* during warmup actors may only fill the buffer to here */

    Stats st; /* guarded by stats_mu */
    float recent[RECENT];
    int recent_pos;
    int recent_count;
    EpRec ring[EP_RING];
    int ring_head;
    int ring_tail;

    FILE *csv;
    double start_time;
    long long steps_at_start;
    Renderer renderer;
};

struct Worker {
    Shared *sh;
    Env env;
    Net *policy;
    int seen_generation;
    Rng rng;
    int id;
    long long pending_steps;
    float epsilon;
    double next_frame;
};

static void stats_lock(Shared *sh) { port_mutex_lock(sh->stats_mu); }
static void stats_unlock(Shared *sh) { port_mutex_unlock(sh->stats_mu); }

static float compute_avg10(const float *recent, int count, int pos) {
    int n = count < 10 ? count : 10;
    if (n <= 0) return 0.0f;
    float sum = 0.0f;
    for (int i = 1; i <= n; i++) {
        int idx = (pos - i + RECENT) % RECENT;
        sum += recent[idx];
    }
    return sum / (float)n;
}

/* Worker side: flush accrued steps, refresh epsilon, append the episode record. */
static long long current_env_steps(Shared *sh) {
    stats_lock(sh);
    long long v = sh->st.env_steps;
    stats_unlock(sh);
    return v;
}

static void worker_wait_for_learner(Shared *sh) {
    if (sh->max_lag <= 0) return;
    /* Before the first gradient step the learner is deliberately idle waiting for
     * min-replay; throttling on the learning clock would deadlock the run. Actors
     * may instead run until the buffer is full enough to start learning, then stop,
     * so the learner never inherits a huge backlog of stale steps. */
    if (!sh->learning_started) {
        while (!sh->stop && !port_interrupted && !sh->learning_started &&
               current_env_steps(sh) >= sh->warmup_cap) {
            port_sleep_ms(2);
        }
        if (port_interrupted) sh->stop = 1;
        if (!sh->learning_started) return;
    }
    while (!sh->stop && !port_interrupted &&
           current_env_steps(sh) - sh->trained_steps > sh->max_lag) {
        port_sleep_ms(2);
    }
    if (port_interrupted) sh->stop = 1;
}

static void worker_flush(Shared *sh, Worker *w, long long steps, const EpRec *rec) {    stats_lock(sh);
    sh->st.env_steps += steps;
    w->epsilon = config_epsilon(&sh->cfg, sh->st.env_steps);
    sh->st.epsilon = w->epsilon;
    if (rec) {
        sh->st.episodes++;
        if (rec->score > sh->st.best_score) sh->st.best_score = rec->score;
        sh->recent[sh->recent_pos] = (float)rec->score;
        sh->recent_pos = (sh->recent_pos + 1) % RECENT;
        if (sh->recent_count < RECENT) sh->recent_count++;
        float avg = compute_avg10(sh->recent, sh->recent_count, sh->recent_pos);
        if (avg > sh->st.best_avg10) sh->st.best_avg10 = avg;
        int next = (sh->ring_head + 1) % EP_RING;
        if (next != sh->ring_tail) {
            sh->ring[sh->ring_head] = *rec;
            sh->ring_head = next;
        }
    }
    stats_unlock(sh);
}

static int ring_pop(Shared *sh, EpRec *out) {    int ok = 0;
    stats_lock(sh);
    if (sh->ring_tail != sh->ring_head) {
        *out = sh->ring[sh->ring_tail];
        sh->ring_tail = (sh->ring_tail + 1) % EP_RING;
        ok = 1;
    }
    stats_unlock(sh);
    return ok;
}

static const char *reason_name(int reason) {
    switch (reason) {
        case END_WALL: return "wall";
        case END_SELF: return "self";
        case END_WIN: return "win";
        case END_TIMEOUT: return "timeout";
        default: return "none";
    }
}

static void sync_policy(Worker *w) {
    Shared *sh = w->sh;
    if (w->seen_generation == sh->generation) return;
    port_mutex_lock(sh->policy_mu);
    net_copy(w->policy, dqn_online(sh->dqn));
    w->seen_generation = sh->generation;
    port_mutex_unlock(sh->policy_mu);
}

static void build_hud(Shared *sh, char *out, size_t n, double steps_per_sec) {
    stats_lock(sh);
    Stats st = sh->st;
    float avg10 = compute_avg10(sh->recent, sh->recent_count, sh->recent_pos);
    stats_unlock(sh);

    snprintf(out, n,
             "ep %lld | step %lld | eps %.3f | score avg10 %.1f best %d | "
             "upd %d | loss %.3f | %s | %.0f st/s",
             st.episodes, st.env_steps, config_epsilon(&sh->cfg, st.env_steps), avg10,
             st.best_score, dqn_updates(sh->dqn), dqn_last_loss(sh->dqn),
             net_device_name(dqn_online(sh->dqn)), steps_per_sec);
}

static void draw_hud_line(Shared *sh, const char *extra) {
    char hud[256];
    char spark[80];
    double now = port_now_seconds();
    double elapsed = now - sh->start_time;
    double sps = 0.0;
    if (elapsed > 0.0) {
        stats_lock(sh);
        double steps = (double)(sh->st.env_steps - sh->steps_at_start);
        stats_unlock(sh);
        sps = steps / elapsed;
    }
    build_hud(sh, hud, sizeof(hud), sps);

    stats_lock(sh);
    int count = sh->recent_count;
    int pos = sh->recent_pos;
    float recent[RECENT];
    memcpy(recent, sh->recent, sizeof(recent));
    stats_unlock(sh);

    const char *levels = " .:-=+*#%@";
    int n = count < 40 ? count : 40;
    int k = 0;
    for (int i = n; i >= 1 && k < (int)sizeof(spark) - 1; i--) {
        int idx = (pos - i + RECENT * 2) % RECENT;
        float v = recent[idx];
        int lvl = (int)(v / 10.0f);
        if (lvl > 9) lvl = 9;
        if (lvl < 0) lvl = 0;
        spark[k++] = levels[lvl];
    }
    spark[k] = '\0';

    printf("\x1b[H%s\n%s\n", hud, spark);
    if (extra && extra[0]) printf("%s\n", extra);
    printf("\x1b[J");
    fflush(stdout);
}

static void worker_episode_done(Shared *sh, Worker *w) {
    EpRec rec;
    rec.score = w->env.score;
    rec.steps = w->env.steps;
    rec.reason = w->env.end_reason;
    worker_flush(sh, w, w->pending_steps, &rec);
    w->pending_steps = 0;
    worker_wait_for_learner(sh);
}

static void worker_main(void *arg) {
    Worker *w = (Worker *)arg;
    Shared *sh = w->sh;
    float s[STATE_DIM], s2[STATE_DIM], q[ACTION_COUNT];
    char hud[256];
    char spark[80];

    while (!sh->stop) {
        env_reset(&w->env);
        env_observe(&w->env, s);
        int done = 0;
        while (!done) {
            sync_policy(w);

            float eps = w->epsilon;
            int action;
            if (eps > 0.0f && rng_uniform(&w->rng) < eps) {
                action = rng_int(&w->rng, ACTION_COUNT);
            } else {
                net_forward(w->policy, s, q);
                action = dqn_argmax(q, ACTION_COUNT, &w->rng);
            }

            float reward = 0.0f;
            env_step(&w->env, action, &reward, &done);
            env_observe(&w->env, s2);

            port_mutex_lock(sh->replay_mu);
            replay_push(sh->replay, s, action, reward, s2, done);
            port_mutex_unlock(sh->replay_mu);

            memcpy(s, s2, sizeof(s));
            w->pending_steps++;
            if (w->pending_steps >= 32) {
                worker_flush(sh, w, w->pending_steps, NULL);
                w->pending_steps = 0;
                /* Back-pressure: do not outrun the learner by more than max_lag. */
                worker_wait_for_learner(sh);
            }

            if (sh->cfg.visual) {
                const char *levels = " .:-=+*#%@";
                stats_lock(sh);
                int count = sh->recent_count;
                int pos = sh->recent_pos;
                float recent[RECENT];
                memcpy(recent, sh->recent, sizeof(recent));
                Stats st = sh->st;
                stats_unlock(sh);
                int n = count < 36 ? count : 36;
                int k = 0;
                for (int i = n; i >= 1; i--) {
                    int idx = (pos - i + RECENT * 2) % RECENT;
                    int lvl = (int)(recent[idx] / 10.0f);
                    if (lvl > 9) lvl = 9;
                    if (lvl < 0) lvl = 0;
                    spark[k++] = levels[lvl];
                }
                spark[k] = '\0';
                snprintf(hud, sizeof(hud),
                         "ep %lld | alpha %d | score %d | step %d | eps %.3f | best %d",
                         st.episodes, w->id, w->env.score, w->env.steps,
                         config_epsilon(&sh->cfg, st.env_steps), st.best_score);
                render_frame(&sh->renderer, &w->env, hud);
                render_flush(&sh->renderer);
                printf("%s\n", spark);
                fflush(stdout);
                double target = 1.0;
                if (sh->cfg.fps > 0) target = 1.0 / (double)sh->cfg.fps;
                double now = port_now_seconds();
                if (now < w->next_frame) port_sleep_ms((unsigned)((w->next_frame - now) * 1000.0) + 1);
                w->next_frame = now + target;
            }
        }
        worker_episode_done(sh, w);

        if (sh->episode_limit > 0) {
            stats_lock(sh);
            long long done_eps = sh->st.episodes;
            stats_unlock(sh);
            if (done_eps >= sh->episode_limit) break;
        }
    }
}

static int save_now(Shared *sh, const char *path, int include_replay, int quiet) {
    char err[256] = {0};
    Stats snapshot;
    stats_lock(sh);
    snapshot = sh->st;
    snapshot.updates = dqn_updates(sh->dqn);
    stats_unlock(sh);

    port_mkdir_parent(path);
    if (ckpt_save(path, &sh->cfg, sh->dqn, sh->replay, &snapshot, include_replay, err,
                 sizeof(err)) != 0) {
        fprintf(stderr, "checkpoint save failed: %s\n", err);
        return -1;
    }
    if (sh->cfg.keep_checkpoints) {
        char snap[512];
        snprintf(snap, sizeof(snap), "%s.step%lld.dqn", path, snapshot.env_steps);
        if (ckpt_save(snap, &sh->cfg, sh->dqn, sh->replay, &snapshot, include_replay, err,
                      sizeof(err)) != 0) {
            fprintf(stderr, "snapshot save failed: %s\n", err);
        }
    }
    if (!quiet) fprintf(stderr, "[ckpt] saved %s (step %lld)\n", path, snapshot.env_steps);
    return 0;
}

/* Writes finished episodes to the optional CSV log. */
static void pump_csv(Shared *sh) {
    EpRec rec;
    while (sh->csv && ring_pop(sh, &rec)) {
        stats_lock(sh);
        long long ep = sh->st.episodes;
        long long st = sh->st.env_steps;
        stats_unlock(sh);
        fprintf(sh->csv, "%lld,%lld,%d,%d,%s,%.4f\n", ep, st, rec.score, rec.steps,
                reason_name(rec.reason), (double)config_epsilon(&sh->cfg, st));
        fflush(sh->csv);
    }
}

static void print_banner(const Config *cfg, long long resume_step) {
    printf("snake-ai dqn trainer\n");
    printf("  board      : %dx%d (obs dim %d)\n", cfg->env.width, cfg->env.height, STATE_DIM);
    printf("  network    : %d-%d-%d%s\n", STATE_DIM, cfg->hidden, cfg->hidden, "-4");
    printf("  workers    : %d, batch %d, buffer %d\n", cfg->workers, cfg->batch_size,
           cfg->buffer_capacity);
    printf("  optimiser  : Adam lr %.4g, gamma %.3f, target sync %d, double-dqn %s\n", (double)cfg->lr,
           (double)cfg->gamma, cfg->target_sync, cfg->double_dqn ? "on" : "off");
    printf("  rewards    : food %+.2f death %+.2f step %+.3f closer %+.2f\n",
           (double)cfg->env.reward_food, (double)cfg->env.reward_death, (double)cfg->env.reward_step,
           (double)cfg->env.reward_closer);
    if (resume_step > 0) printf("  resumed at : step %lld\n", resume_step);
    printf("\n");
}

int train_run(Config *cfg_in) {
    Config cfg = *cfg_in;
    Shared sh;
    memset(&sh, 0, sizeof(sh));
    sh.cfg = cfg;
    sh.episode_limit = cfg.episodes;
    sh.start_time = port_now_seconds();

    char err[256] = {0};

    DqnCfg dc;
    memset(&dc, 0, sizeof(dc));
    dc.state_dim = STATE_DIM;
    dc.action_count = ACTION_COUNT;
    dc.hidden = cfg.hidden;
    dc.device = cfg.device;
    dc.batch_size = cfg.batch_size;
    dc.gamma = cfg.gamma;
    dc.lr = cfg.lr;
    dc.double_dqn = cfg.double_dqn;
    dc.huber_delta = cfg.huber_delta;

    sh.dqn = dqn_create(&dc, cfg.seed, err, sizeof(err));
    if (!sh.dqn) {
        fprintf(stderr, "cannot create agent: %s\n", err);
        return -1;
    }
    sh.replay = replay_create(cfg.buffer_capacity, STATE_DIM);
    if (!sh.replay) {
        fprintf(stderr, "cannot allocate replay buffer\n");
        return -1;
    }
    sh.replay_mu = port_mutex_create();
    sh.policy_mu = port_mutex_create();
    sh.stats_mu = port_mutex_create();
    if (!sh.replay_mu || !sh.policy_mu || !sh.stats_mu) {
        fprintf(stderr, "cannot create mutexes\n");
        return -1;
    }

    long long resume_step = 0;
    if (cfg.resume_path[0]) {
        Config stored;
        CkptMeta meta;
        if (ckpt_peek(cfg.resume_path, &stored, &meta, err, sizeof(err)) != 0) {
            fprintf(stderr, "cannot resume: %s\n", err);
            return -1;
        }
        if (ckpt_check_shape(&meta, sh.dqn, err, sizeof(err)) != 0) {
            fprintf(stderr, "cannot resume: %s (use --hidden/--width/--height that match)\n", err);
            return -1;
        }
        /* Adopt the stored board size unless the caller overrode it on the CLI. */
        if (!cfg.cli_width_set) cfg.env.width = stored.env.width;
        if (!cfg.cli_height_set) cfg.env.height = stored.env.height;
        sh.cfg = cfg;
        if (stored.hidden != cfg.hidden)
            fprintf(stderr, "warning: checkpoint hidden=%d but --hidden=%d\n", stored.hidden,
                    cfg.hidden);
        if (stored.env.width != cfg.env.width || stored.env.height != cfg.env.height)
            fprintf(stderr,
                    "warning: checkpoint board %dx%d but this run uses %dx%d (policy still loads)\n",
                    stored.env.width, stored.env.height, cfg.env.width, cfg.env.height);
        if (ckpt_load(cfg.resume_path, sh.dqn, sh.replay, &sh.st, cfg.save_replay, err,
                      sizeof(err)) != 0) {
            fprintf(stderr, "cannot resume: %s\n", err);
            return -1;
        }
        if (err[0]) fprintf(stderr, "warning: %s\n", err);
        resume_step = sh.st.env_steps;
    }

    if (!cfg.quiet) print_banner(&cfg, resume_step);
    sh.steps_at_start = sh.st.env_steps;
    sh.trained_steps = sh.st.env_steps;
    sh.max_lag = (cfg.train_every > 0 && cfg.train_every_den > 0 && cfg.max_lag > 0)
                     ? (long long)cfg.max_lag
                     : 0;
    sh.warmup_cap = sh.st.env_steps + sh.max_lag + cfg.min_replay
                    + (long long)cfg.batch_size * 4;

    if (cfg.log_path[0]) {
        port_mkdir_parent(cfg.log_path);
        sh.csv = fopen(cfg.log_path, "w");
        if (sh.csv) fprintf(sh.csv, "episode,env_steps,score,steps,end_reason,epsilon\n");
        else fprintf(stderr, "warning: cannot open log %s\n", cfg.log_path);
    }

    if (cfg.visual) {
        cfg.workers = 1;
        render_init(&sh.renderer, cfg.env.width, cfg.env.height, 1);
        port_terminal_raw(1);
        port_alt_screen(1);
    }

    int nworkers = cfg.workers < 1 ? 1 : cfg.workers;
    Worker *workers = (Worker *)calloc((size_t)nworkers, sizeof(Worker));
    PortThread **threads = (PortThread **)calloc((size_t)nworkers, sizeof(PortThread *));
    if (!workers || !threads) {
        fprintf(stderr, "cannot allocate workers\n");
        return -1;
    }

    for (int i = 0; i < nworkers; i++) {
        Worker *w = &workers[i];
        w->sh = &sh;
        w->id = i;
        w->rng = rng_seed(cfg.seed + (unsigned)(i * 7919) + 1u);
        w->epsilon = config_epsilon(&cfg, sh.st.env_steps);
        env_init(&w->env, &cfg.env, cfg.seed + (unsigned)(i * 104729));
        w->policy = net_create((NetDevice)cfg.device, STATE_DIM, cfg.hidden, ACTION_COUNT,
                               cfg.seed + (unsigned)i, err, sizeof(err));
        if (!w->policy) {
            fprintf(stderr, "cannot create worker network: %s\n", err);
            sh.stop = 1;
            break;
        }
        port_mutex_lock(sh.policy_mu);
        net_copy(w->policy, dqn_online(sh.dqn));
        port_mutex_unlock(sh.policy_mu);
        w->seen_generation = sh.generation;
        threads[i] = port_thread_start(worker_main, w);
        if (!threads[i]) {
            fprintf(stderr, "cannot start worker %d\n", i);
            sh.stop = 1;
            break;
        }
    }

    long long next_save = cfg.save_every > 0 ? sh.st.env_steps + cfg.save_every : 0;
    double next_hud = port_now_seconds();
    double last_ckpt_step = (double)sh.st.env_steps;
    int trained_total = 0;

    while (!sh.stop) {
        if (port_interrupted) {
            sh.stop = 1;
            break;
        }
        if (sh.episode_limit > 0) {
            stats_lock(&sh);
            long long done_eps = sh.st.episodes;
            stats_unlock(&sh);
            if (done_eps >= sh.episode_limit) {
                sh.stop = 1;
                break;
            }
        }

        double now = port_now_seconds();
        if (!cfg.quiet && !cfg.visual && now >= next_hud) {
            char extra[160];
            extra[0] = '\0';
            if (next_save > 0)
                snprintf(extra, sizeof(extra), "next checkpoint at %lld steps",
                         (long long)next_save);
            draw_hud_line(&sh, extra);
            next_hud = now + 0.15;
        }
        pump_csv(&sh);

        stats_lock(&sh);
        long long steps_now = sh.st.env_steps;
        stats_unlock(&sh);

        if (cfg.max_steps > 0 && steps_now >= cfg.max_steps) {
            sh.stop = 1;
            break;
        }

        if (next_save > 0 && steps_now >= next_save) {
            save_now(&sh, cfg.save_path, cfg.save_replay, cfg.quiet);
            next_save = steps_now + cfg.save_every;
            last_ckpt_step = (double)steps_now;
        }

        /* Gradient steps paced against collected environment steps. */
        long long target_updates = steps_now * (long long)cfg.train_every /
                                   (long long)(cfg.train_every_den > 0 ? cfg.train_every_den : 1);
        int did_update = 0;
        for (int k = 0; k < 24; k++) {
            if (dqn_updates(sh.dqn) >= target_updates) break;

            port_mutex_lock(sh.replay_mu);
            int have = sh.replay->count;
            if (have >= cfg.min_replay && have >= cfg.batch_size) {
                dqn_prepare_batch(sh.dqn, sh.replay);
            }
            port_mutex_unlock(sh.replay_mu);
            if (have < cfg.min_replay || have < cfg.batch_size) break;

            port_mutex_lock(sh.policy_mu);
            dqn_apply(sh.dqn);
            sh.generation++;
            port_mutex_unlock(sh.policy_mu);

            if (cfg.target_sync > 0 && dqn_updates(sh.dqn) % cfg.target_sync == 0) {
                dqn_sync_target(sh.dqn);
            }
            trained_total++;
            did_update = 1;
            sh.learning_started = 1;
        }

        if (cfg.train_every > 0 && cfg.train_every_den > 0) {
            sh.trained_steps = (long long)dqn_updates(sh.dqn) * (long long)cfg.train_every_den /
                               (long long)cfg.train_every;
        } else {
            sh.trained_steps = steps_now;
        }
        if (!did_update) port_sleep_ms(2);
    }

    sh.stop = 1;
    for (int i = 0; i < nworkers; i++) port_thread_join(threads[i]);

    /* Drain remaining per-worker step counts into the shared stats. */
    for (int i = 0; i < nworkers; i++) {
        if (workers[i].pending_steps > 0) worker_flush(&sh, &workers[i], workers[i].pending_steps, NULL);
        workers[i].pending_steps = 0;
    }

    pump_csv(&sh);
    if (sh.csv) fclose(sh.csv);

    stats_lock(&sh);
    Stats final_stats = sh.st;
    stats_unlock(&sh);
    final_stats.updates = dqn_updates(sh.dqn);

    if (save_now(&sh, cfg.save_path, cfg.save_replay, 0) == 0 && !cfg.quiet) {
        printf("model saved to %s\n", cfg.save_path);
    }

    if (cfg.visual) {
        port_alt_screen(0);
        port_terminal_raw(0);
        render_free(&sh.renderer);
    }

    if (!cfg.quiet) {
        double elapsed = port_now_seconds() - sh.start_time;
        printf("\nsummary\n");
        printf("  episodes   : %lld\n", final_stats.episodes);
        printf("  env steps  : %lld\n", final_stats.env_steps);
        printf("  updates    : %lld\n", final_stats.updates);
        printf("  best score : %d (best 10-ep average %.2f)\n", final_stats.best_score,
               (double)final_stats.best_avg10);
        printf("  wall time  : %.1f s (%.0f steps/s)\n", elapsed,
               elapsed > 0.0 ? (double)(final_stats.env_steps - sh.steps_at_start) / elapsed : 0.0);
        printf("  model      : %s%s\n", cfg.save_path, cfg.save_replay ? " (includes replay buffer)" : "");
    }

    for (int i = 0; i < nworkers; i++) {
        net_destroy(workers[i].policy);
        env_free(&workers[i].env);
    }
    free(workers);
    free(threads);
    port_mutex_destroy(sh.replay_mu);
    port_mutex_destroy(sh.policy_mu);
    port_mutex_destroy(sh.stats_mu);
    replay_free(sh.replay);
    dqn_free(sh.dqn);
    (void)trained_total;
    (void)last_ckpt_step;
    *cfg_in = cfg;
    return 0;
}
