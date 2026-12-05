/* Unit tests: rules, collisions, replay buffer, MLP gradients, DQN update and
 * checkpoint round trip. Run with `make test`. */
#include "ckpt.h"
#include "config.h"
#include "dqn.h"
#include "env.h"
#include "net.h"
#include "replay.h"
#include "rng.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, ...)                                                             \
    do {                                                                             \
        g_checks++;                                                                  \
        if (!(cond)) {                                                               \
            g_failures++;                                                            \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                               \
            printf(__VA_ARGS__);                                                     \
            printf("\n");                                                            \
        }                                                                            \
    } while (0)

static void check_cells(const Env *env) {
    CHECK(env->len > 0 && env->len <= env->area, "length %d out of range (area %d)", env->len,
          env->area);
    for (int i = 0; i < env->len; i++) {
        CHECK(env->cells[i].x >= 0 && env->cells[i].x < env->cfg.width, "body x %d out of bounds",
              env->cells[i].x);
        CHECK(env->cells[i].y >= 0 && env->cells[i].y < env->cfg.height, "body y %d out of bounds",
              env->cells[i].y);
        for (int j = i + 1; j < env->len; j++) {
            CHECK(!(env->cells[i].x == env->cells[j].x && env->cells[i].y == env->cells[j].y),
                  "duplicate body cell (%d,%d) at %d and %d", env->cells[i].x, env->cells[i].y, i,
                  j);
        }
    }
}

static void test_env_invariants(void) {
    EnvCfg cfg;
    env_cfg_default(&cfg, 8, 8);
    Env env;
    env_init(&env, &cfg, 11);
    Rng rng = rng_seed(99);

    for (int ep = 0; ep < 300; ep++) {
        env_reset(&env);
        int done = 0;
        while (!done) {
            check_cells(&env);
            if (!env.won) {
                int food_on_body = 0;
                for (int i = 0; i < env.len; i++)
                    if (env.cells[i].x == env.food.x && env.cells[i].y == env.food.y)
                        food_on_body = 1;
                CHECK(!food_on_body, "food spawned on the snake at (%d,%d)", env.food.x, env.food.y);
                CHECK(env.food.x >= 0 && env.food.x < cfg.width && env.food.y >= 0 &&
                          env.food.y < cfg.height,
                      "food out of bounds");
            }
            float state[STATE_DIM];
            env_observe(&env, state);
            for (int k = 0; k < 3; k++)
                CHECK(state[k] == 0.0f || state[k] == 1.0f, "danger bit %d is %.3f", k,
                      (double)state[k]);
            for (int k = 9; k <= 13; k++)
                CHECK(state[k] >= -1.0f && state[k] <= 1.0f, "state[%d]=%.3f out of range", k,
                      (double)state[k]);
            float reward = 0.0f;
            env_step(&env, rng_int(&rng, ACTION_COUNT), &reward, &done);
            CHECK(isfinite(reward), "non-finite reward");
        }
        CHECK(env.end_reason != END_NONE, "episode ended without a reason");
    }
    env_free(&env);
    printf("env invariants  : 300 random episodes on 8x8\n");
}

static void test_env_collisions(void) {
    EnvCfg cfg;
    env_cfg_default(&cfg, 8, 8);
    Env env;
    env_init(&env, &cfg, 5);
    float reward;
    int done;

    /* Straight into the top wall. */
    env_reset(&env);
    env.cells[0].x = 3;
    env.cells[0].y = 0;
    env.cells[1].x = 3;
    env.cells[1].y = 1;
    env.cells[2].x = 3;
    env.cells[2].y = 2;
    env.dir = ACT_UP;
    done = 0;
    env_step(&env, ACT_UP, &reward, &done);
    CHECK(done && env.end_reason == END_WALL, "expected wall death, got reason %d", env.end_reason);

    /* Turn into the second segment: head (3,1) heading down, body hooks around. */
    env_reset(&env);
    env.len = 5;
    env.cells[0].x = 3;
    env.cells[0].y = 1;
    env.cells[1].x = 3;
    env.cells[1].y = 2;
    env.cells[2].x = 2;
    env.cells[2].y = 2;
    env.cells[3].x = 2;
    env.cells[3].y = 3;
    env.cells[4].x = 3;
    env.cells[4].y = 3;
    env.dir = ACT_DOWN;
    done = 0;
    env_step(&env, ACT_DOWN, &reward, &done);
    CHECK(done && env.end_reason == END_SELF, "expected self death, got reason %d", env.end_reason);

    /* Reverse input is ignored instead of killing the snake. */
    env_reset(&env);
    int start_dir = env.dir;
    done = 0;
    env_step(&env, (start_dir + 2) % ACTION_COUNT, &reward, &done);
    CHECK(!done && env.dir == start_dir, "reverse input should be ignored");
    env_free(&env);

    /* Step cap truncation. */
    EnvCfg short_cfg;
    env_cfg_default(&short_cfg, 6, 6);
    short_cfg.max_episode_steps = 2;
    Env env2;
    env_init(&env2, &short_cfg, 3);
    env_reset(&env2);
    done = 0;
    int steps = 0;
    while (!done && steps < 100) {
        env_step(&env2, ACT_RIGHT, &reward, &done);
        steps++;
    }
    CHECK(done && env2.end_reason == END_TIMEOUT, "episode should end at the step cap, reason %d",
          env2.end_reason);
    env_free(&env2);
    printf("env collisions  : wall, self, reverse guard, timeout\n");
}

static void test_replay_fifo(void) {
    Replay *r = replay_create(4, STATE_DIM);
    float s[STATE_DIM];
    memset(s, 0, sizeof(s));
    for (int i = 0; i < 10; i++) {
        s[0] = (float)i;
        replay_push(r, s, i % ACTION_COUNT, (float)i, s, 0);
    }
    CHECK(r->count == 4, "count should cap at capacity, got %d", r->count);
    Rng rng = rng_seed(1);
    float bs[4 * STATE_DIM], bn[4 * STATE_DIM], br[4];
    int ba[4], bd[4];
    replay_sample(r, &rng, 4, bs, ba, br, bn, bd);
    for (int i = 0; i < 4; i++) {
        CHECK(br[i] >= 6.0f && br[i] <= 9.0f, "sampled stale reward %.1f", (double)br[i]);
        CHECK(bs[i * STATE_DIM] >= 6.0f && bs[i * STATE_DIM] <= 9.0f, "sampled stale state %.1f",
              (double)bs[i * STATE_DIM]);
    }
    replay_free(r);
    printf("replay buffer   : ring behaviour\n");
}

static float mean_squared_loss(Net *net, const float *states, const int *actions,
                               const float *targets, int batch, int in_dim) {
    float q[16];
    float loss = 0.0f;
    for (int b = 0; b < batch; b++) {
        net_forward(net, states + (size_t)b * in_dim, q);
        float e = q[actions[b]] - targets[b];
        loss += 0.5f * e * e;
    }
    return loss / (float)batch;
}

static void test_gradients(void) {
    const int in_dim = 4, hidden = 6, out_dim = 3, batch = 4;
    char err[128] = {0};
    Net *net = net_create(NET_DEVICE_CPU, in_dim, hidden, out_dim, 77, err, sizeof(err));
    CHECK(net != NULL, "net_create failed: %s", err);
    if (!net) return;

    int n = net_param_count(net);
    float *p0 = (float *)malloc(sizeof(float) * (size_t)n);
    float *pwork = (float *)malloc(sizeof(float) * (size_t)n);
    float *grads = (float *)malloc(sizeof(float) * (size_t)n);
    float states[4 * 4], targets[4];
    int actions[4];
    Rng rng = rng_seed(5);
    for (int i = 0; i < batch * in_dim; i++) states[i] = rng_uniform(&rng);
    for (int i = 0; i < batch; i++) {
        actions[i] = rng_int(&rng, out_dim);
        targets[i] = rng_uniform(&rng);
    }

    net_get_params(net, p0);
    net_train_batch(net, states, actions, targets, batch, 1e-3f, 0.0f);
    net_get_grads(net, grads);

    const float eps = 2e-3f;
    int compared = 0;
    int bad = 0;
    for (int i = 0; i < n; i++) {
        memcpy(pwork, p0, sizeof(float) * (size_t)n);
        pwork[i] = p0[i] + eps;
        net_set_params(net, pwork);
        float lp = mean_squared_loss(net, states, actions, targets, batch, in_dim);
        pwork[i] = p0[i] - eps;
        net_set_params(net, pwork);
        float lm = mean_squared_loss(net, states, actions, targets, batch, in_dim);
        float numeric = (lp - lm) / (2.0f * eps);
        /* Gradients are summed over the batch; compare against the mean loss. */
        float analytic = grads[i] / (float)batch;
        compared++;
        if (fabsf(numeric - analytic) > 5e-3f + 0.02f * fabsf(numeric)) {
            bad++;
            if (bad <= 3)
                printf("  grad mismatch at %d: analytic %.5f numeric %.5f\n", i, (double)analytic,
                       (double)numeric);
        }
    }
    CHECK(bad == 0, "%d of %d gradients disagree with numeric differentiation", bad, compared);
    printf("mlp gradients   : %d params checked against numeric differentiation\n", compared);

    free(p0);
    free(pwork);
    free(grads);
    net_destroy(net);
}

static void test_dqn_updates(void) {
    DqnCfg dc;
    memset(&dc, 0, sizeof(dc));
    dc.state_dim = STATE_DIM;
    dc.action_count = ACTION_COUNT;
    dc.hidden = 16;
    dc.device = (int)NET_DEVICE_CPU;
    dc.batch_size = 8;
    dc.gamma = 0.95f;
    dc.lr = 1e-3f;
    dc.double_dqn = 1;
    dc.huber_delta = 1.0f;

    char err[128] = {0};
    DQN *dqn = dqn_create(&dc, 3, err, sizeof(err));
    CHECK(dqn != NULL, "dqn_create failed: %s", err);
    if (!dqn) return;
    Replay *r = replay_create(512, STATE_DIM);
    EnvCfg cfg;
    env_cfg_default(&cfg, 8, 8);
    Env env;
    env_init(&env, &cfg, 21);
    Rng rng = rng_seed(31);
    float s[STATE_DIM], s2[STATE_DIM];

    int episodes = 0;
    while (r->count < 400 && episodes < 200) {
        env_reset(&env);
        env_observe(&env, s);
        int done = 0;
        while (!done) {
            float reward = 0.0f;
            int a = rng_int(&rng, ACTION_COUNT);
            env_step(&env, a, &reward, &done);
            env_observe(&env, s2);
            replay_push(r, s, a, reward, s2, done);
            memcpy(s, s2, sizeof(s));
        }
        episodes++;
    }
    CHECK(r->count >= 8, "not enough collected transitions");

    float first_loss = -1.0f;
    for (int i = 0; i < 40; i++) {
        dqn_update(dqn, r);
        if (i == 0) first_loss = dqn_last_loss(dqn);
    }
    CHECK(dqn_updates(dqn) == 40, "update counter is %d", dqn_updates(dqn));
    CHECK(isfinite(dqn_last_loss(dqn)), "loss is not finite");
    (void)first_loss;

    float *before = (float *)malloc(sizeof(float) * (size_t)net_param_count(dqn_online(dqn)));
    float *after = (float *)malloc(sizeof(float) * (size_t)net_param_count(dqn_online(dqn)));
    net_get_params(dqn_online(dqn), before);
    for (int i = 0; i < 10; i++) dqn_update(dqn, r);
    net_get_params(dqn_online(dqn), after);
    CHECK(memcmp(before, after, sizeof(float) * (size_t)net_param_count(dqn_online(dqn))) != 0,
          "weights did not change during training");

    free(before);
    free(after);
    replay_free(r);
    env_free(&env);
    dqn_free(dqn);
    printf("dqn updates     : %d collected, 50 gradient steps, loss finite\n", 400);
}

static void test_ckpt_roundtrip(void) {
    Config cfg;
    config_defaults(&cfg);
    cfg.hidden = 16;
    cfg.batch_size = 4;
    cfg.buffer_capacity = 64;
    cfg.save_replay = 1;

    DqnCfg dc;
    memset(&dc, 0, sizeof(dc));
    dc.state_dim = STATE_DIM;
    dc.action_count = ACTION_COUNT;
    dc.hidden = cfg.hidden;
    dc.device = (int)NET_DEVICE_CPU;
    dc.batch_size = cfg.batch_size;
    dc.gamma = cfg.gamma;
    dc.lr = cfg.lr;
    dc.double_dqn = 1;
    dc.huber_delta = 1.0f;

    const char *path = "tmp_test_ckpt.dqn";
    char err[256] = {0};
    DQN *a = dqn_create(&dc, 4, err, sizeof(err));
    Replay *ra = replay_create(cfg.buffer_capacity, STATE_DIM);
    Rng rng = rng_seed(13);
    float s[STATE_DIM], s2[STATE_DIM];
    for (int i = 0; i < STATE_DIM; i++) s[i] = rng_uniform(&rng);
    for (int i = 0; i < 40; i++) {
        for (int k = 0; k < STATE_DIM; k++) s2[k] = rng_uniform(&rng);
        replay_push(ra, s, rng_int(&rng, ACTION_COUNT), rng_uniform(&rng), s2,
                    i % 7 == 0 ? 1 : 0);
    }
    /* Make sure the weights differ from a fresh initialisation. */
    for (int i = 0; i < 5; i++) {
        replay_push(ra, s, 0, 1.0f, s2, 1);
        dqn_update(a, ra);
    }
    Stats st;
    memset(&st, 0, sizeof(st));
    st.env_steps = 1234;
    st.episodes = 56;
    st.best_score = 9;
    st.best_avg10 = 4.25f;
    st.epsilon = 0.31f;
    CHECK(ckpt_save(path, &cfg, a, ra, &st, 1, err, sizeof(err)) == 0, "save failed: %s", err);

    DQN *b = dqn_create(&dc, 4, err, sizeof(err));
    Replay *rb = replay_create(cfg.buffer_capacity, STATE_DIM);
    Stats st2;
    memset(&st2, 0, sizeof(st2));
    CHECK(ckpt_load(path, b, rb, &st2, 1, err, sizeof(err)) == 0, "load failed: %s", err);

    int n = net_param_count(dqn_online(a));
    float *pa = (float *)malloc(sizeof(float) * (size_t)n);
    float *pb = (float *)malloc(sizeof(float) * (size_t)n);
    net_get_params(dqn_online(a), pa);
    net_get_params(dqn_online(b), pb);
    CHECK(memcmp(pa, pb, sizeof(float) * (size_t)n) == 0, "online weights differ after reload");
    net_get_params(dqn_target(a), pa);
    net_get_params(dqn_target(b), pb);
    CHECK(memcmp(pa, pb, sizeof(float) * (size_t)n) == 0, "target weights differ after reload");

    CHECK(rb->count == ra->count && rb->pos == ra->pos, "replay shape differs (%d/%d vs %d/%d)",
          rb->count, rb->pos, ra->count, ra->pos);
    CHECK(st2.env_steps == 1234, "env_steps restored as %lld", (long long)st2.env_steps);
    CHECK(st2.episodes == 56, "episodes restored as %lld", (long long)st2.episodes);
    CHECK(fabsf(st2.epsilon - 0.31f) < 1e-6f, "epsilon restored as %.4f", (double)st2.epsilon);

    CkptMeta meta;
    CHECK(ckpt_peek(path, &cfg, &meta, err, sizeof(err)) == 0, "peek failed: %s", err);
    CHECK(meta.state_dim == STATE_DIM && meta.hidden == cfg.hidden, "meta shape mismatch");

    free(pa);
    free(pb);
    remove(path);
    replay_free(ra);
    replay_free(rb);
    dqn_free(a);
    dqn_free(b);
    printf("checkpoint      : save/load round trip\n");
}

int main(void) {
    printf("snake-ai unit tests\n");
    test_env_invariants();
    test_env_collisions();
    test_replay_fifo();
    test_gradients();
    test_dqn_updates();
    test_ckpt_roundtrip();

    printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
