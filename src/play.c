#include "play.h"

#include "ckpt.h"
#include "dqn.h"
#include "env.h"
#include "port.h"
#include "render.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *play_reason(int reason) {
    switch (reason) {
        case END_WALL: return "hit wall";
        case END_SELF: return "bit itself";
        case END_WIN: return "filled the board";
        case END_TIMEOUT: return "step limit";
        default: return "stopped";
    }
}

int human_run(Config *cfg) {
    Env env;
    env_init(&env, &cfg->env, cfg->seed);
    Renderer renderer;
    render_init(&renderer, cfg->env.width, cfg->env.height, 1);
    port_terminal_raw(1);
    port_alt_screen(1);

    int quit = 0;
    int paused = 0;
    int best = 0;
    printf("human mode: w/a/s/d to steer, q quit, p pause, r restart\n");
    fflush(stdout);

    while (!quit && !port_interrupted) {
        env_reset(&env);
        int done = 0;
        double next_frame = port_now_seconds();
        while (!done) {
            int key = port_getch();
            if (key == 'q' || key == 'Q') {
                quit = 1;
                break;
            }
            if (key == 'p' || key == 'P') {
                paused = !paused;
                key = -1;
            }
            if (key == 'r' || key == 'R') break;

            int action = env.dir;
            if (key == 'w' || key == 'W') action = ACT_UP;
            else if (key == 'a' || key == 'A') action = ACT_LEFT;
            else if (key == 's' || key == 'S') action = ACT_DOWN;
            else if (key == 'd' || key == 'D') action = ACT_RIGHT;

            if (!paused) {
                float reward = 0.0f;
                env_step(&env, action, &reward, &done);
            } else {
                port_sleep_ms(20);
            }

            char hud[160];
            snprintf(hud, sizeof(hud),
                     "human | score %d | best %d | steps %d | %s | q quit, p pause, r restart",
                     env.score, best > env.score ? best : env.score, env.steps,
                     paused ? "paused" : "running");
            render_frame(&renderer, &env, hud);
            render_flush(&renderer);

            double now = port_now_seconds();
            double fps = cfg->fps > 0 ? (double)cfg->fps : 20.0;
            if (now < next_frame) port_sleep_ms((unsigned)((next_frame - now) * 1000.0) + 1);
            next_frame = port_now_seconds() + 1.0 / fps;
        }
        if (env.score > best) best = env.score;
        if (!quit && !port_interrupted) {
            char hud[160];
            snprintf(hud, sizeof(hud), "game over: score %d in %d steps (%s). Press r to restart",
                     env.score, env.steps, play_reason(env.end_reason));
            render_frame(&renderer, &env, hud);
            render_flush(&renderer);
            port_sleep_ms(600);
        }
    }

    port_alt_screen(0);
    port_terminal_raw(0);
    render_free(&renderer);
    printf("human mode finished: best score %d\n", best);
    env_free(&env);
    return 0;
}

int play_run(Config *cfg) {
    char err[256] = {0};
    if (!cfg->resume_path[0]) {
        fprintf(stderr, "error: play needs --model <checkpoint>\n");
        return 2;
    }

    Config stored;
    CkptMeta meta;
    if (ckpt_peek(cfg->resume_path, &stored, &meta, err, sizeof(err)) != 0) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }

    /* Unless explicitly overridden, replay on the board the model was trained on. */
    if (!cfg->cli_width_set) cfg->env.width = stored.env.width;
    if (!cfg->cli_height_set) cfg->env.height = stored.env.height;
    if (cfg->env.max_episode_steps <= 0) cfg->env.max_episode_steps = stored.env.max_episode_steps;
    cfg->env.reward_food = stored.env.reward_food;
    cfg->env.reward_death = stored.env.reward_death;
    cfg->env.reward_step = stored.env.reward_step;
    cfg->env.reward_closer = stored.env.reward_closer;
    cfg->hidden = meta.hidden;

    DqnCfg dc;
    memset(&dc, 0, sizeof(dc));
    dc.state_dim = STATE_DIM;
    dc.action_count = ACTION_COUNT;
    dc.hidden = meta.hidden;
    dc.device = cfg->device;
    dc.batch_size = 1;
    dc.gamma = stored.gamma;
    dc.lr = stored.lr;
    dc.double_dqn = stored.double_dqn;
    dc.huber_delta = stored.huber_delta;

    DQN *dqn = dqn_create(&dc, cfg->seed, err, sizeof(err));
    if (!dqn) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    Stats st;
    memset(&st, 0, sizeof(st));
    if (ckpt_load(cfg->resume_path, dqn, NULL, &st, 0, err, sizeof(err)) != 0) {
        fprintf(stderr, "error: %s\n", err);
        dqn_free(dqn);
        return 1;
    }

    Env env;
    env_init(&env, &cfg->env, cfg->seed);
    int render = cfg->visual;

    Renderer renderer;
    if (render) {
        render_init(&renderer, cfg->env.width, cfg->env.height, 1);
        port_terminal_raw(1);
        port_alt_screen(1);
    }

    int episodes = cfg->episodes > 0 ? (int)cfg->episodes : 1;
    if (!render && episodes == 1) episodes = 1;
    float state[STATE_DIM], q[ACTION_COUNT];
    double t_start = port_now_seconds();
    int quit = 0;
    int paused = 0;

    printf("loaded %s (trained %lld steps, best score %d, %dx%d)\n", cfg->resume_path,
           (long long)st.env_steps, st.best_score, cfg->env.width, cfg->env.height);
    fflush(stdout);

    for (int ep = 0; ep < episodes && !quit; ep++) {
        env_reset(&env);
        env_observe(&env, state);
        int done = 0;
        while (!done && !quit) {
            int key = port_getch();
            if (key == 'q' || key == 'Q') {
                quit = 1;
                break;
            }
            if (key == 'p' || key == 'P') {
                paused = !paused;
                continue;
            }
            if (key == 'r' || key == 'R') break;
            if (paused) {
                port_sleep_ms(30);
                continue;
            }

            net_forward(dqn_online(dqn), state, q);
            int action = dqn_argmax(q, ACTION_COUNT, NULL);
            float reward = 0.0f;
            env_step(&env, action, &reward, &done);
            env_observe(&env, state);

            if (render) {
                char hud[160];
                snprintf(hud, sizeof(hud),
                         "episode %d | score %d | steps %d | %s | q to quit, p to pause",
                         ep + 1, env.score, env.steps, net_device_name(dqn_online(dqn)));
                render_frame(&renderer, &env, hud);
                render_flush(&renderer);
                if (cfg->fps > 0) port_sleep_ms((unsigned)(1000 / cfg->fps));
            }
        }
        if (!quit) {
            if (render) {
                char hud[160];
                snprintf(hud, sizeof(hud), "episode %d finished: score %d in %d steps (%s)", ep + 1,
                         env.score, env.steps, play_reason(env.end_reason));
                render_frame(&renderer, &env, hud);
                render_flush(&renderer);
                port_sleep_ms(400);
            } else {
                printf("episode %d: score %d, steps %d, %s\n", ep + 1, env.score, env.steps,
                       play_reason(env.end_reason));
            }
        }
    }

    if (render) {
        port_alt_screen(0);
        port_terminal_raw(0);
        render_free(&renderer);
        printf("\n");
    }

    double elapsed = port_now_seconds() - t_start;
    printf("finished: %d episode(s) in %.1f s\n", episodes, elapsed);

    env_free(&env);
    dqn_free(dqn);
    return 0;
}
