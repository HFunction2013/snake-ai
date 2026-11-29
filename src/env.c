#include "env.h"
#include "rng.h"

#include <stdlib.h>
#include <string.h>

void env_cfg_default(EnvCfg *cfg, int width, int height) {
    cfg->width = width;
    cfg->height = height;
    cfg->max_episode_steps = 0;
    cfg->reward_food = 10.0f;
    cfg->reward_death = -10.0f;
    cfg->reward_step = -0.01f;
    cfg->reward_closer = 0.2f;
    cfg->reward_win = 20.0f;
}

int env_area(const Env *env) { return env->area; }

void env_init(Env *env, const EnvCfg *cfg, unsigned seed) {
    memset(env, 0, sizeof(*env));
    env->cfg = *cfg;
    if (env->cfg.width < 4) env->cfg.width = 4;
    if (env->cfg.height < 4) env->cfg.height = 4;
    env->area = env->cfg.width * env->cfg.height;
    env->cells = (Cell *)malloc(sizeof(Cell) * (size_t)env->area);
    env->occupied = (unsigned char *)calloc((size_t)env->area, 1);
    env->rng = rng_seed(seed);
    env_reset(env);
}

void env_free(Env *env) {
    free(env->cells);
    free(env->occupied);
    env->cells = NULL;
    env->occupied = NULL;
}

static int idx(const Env *env, int x, int y) { return y * env->cfg.width + x; }

static void rebuild_occupancy(Env *env) {
    memset(env->occupied, 0, (size_t)env->area);
    for (int i = 0; i < env->len; i++) {
        env->occupied[idx(env, env->cells[i].x, env->cells[i].y)] = 1;
    }
}

static void spawn_food(Env *env) {
    int free_cells = env->area - env->len;
    if (free_cells <= 0) {
        env->won = 1;
        env->food.x = -1;
        env->food.y = -1;
        return;
    }
    rebuild_occupancy(env);
    int pick = rng_int(&env->rng, free_cells);
    for (int y = 0; y < env->cfg.height; y++) {
        for (int x = 0; x < env->cfg.width; x++) {
            if (env->occupied[idx(env, x, y)]) continue;
            if (pick-- == 0) {
                env->food.x = x;
                env->food.y = y;
                return;
            }
        }
    }
    env->food.x = 0;
    env->food.y = 0;
}

void env_reset(Env *env) {
    int cx = env->cfg.width / 2;
    int cy = env->cfg.height / 2;
    env->len = 3;
    env->cells[0].x = cx;
    env->cells[0].y = cy;
    env->cells[1].x = cx - 1;
    env->cells[1].y = cy;
    env->cells[2].x = cx - 2;
    env->cells[2].y = cy;
    env->dir = ACT_RIGHT;
    env->steps = 0;
    env->steps_since_food = 0;
    env->score = 0;
    env->dead = 0;
    env->won = 0;
    env->end_reason = END_NONE;
    spawn_food(env);
    rebuild_occupancy(env);
    env->prev_dist = abs(env->food.x - env->cells[0].x) + abs(env->food.y - env->cells[0].y);
}

int env_action_is_valid(const Env *env, int action) {
    (void)env;
    return action >= 0 && action < ACTION_COUNT;
}

static void step_dir(int dir, int *dx, int *dy) {
    switch (dir) {
        case ACT_UP: *dx = 0; *dy = -1; break;
        case ACT_RIGHT: *dx = 1; *dy = 0; break;
        case ACT_DOWN: *dx = 0; *dy = 1; break;
        default: *dx = -1; *dy = 0; break;
    }
}

void env_step(Env *env, int action, float *reward, int *done) {
    float r = env->cfg.reward_step;
    int dx, dy;

    if (action < 0 || action >= ACTION_COUNT) action = env->dir;
    /* Reversing into your own neck is not allowed; keep the heading instead. */
    if (((action + 2) % 4) != env->dir) env->dir = action;

    step_dir(env->dir, &dx, &dy);
    int nx = env->cells[0].x + dx;
    int ny = env->cells[0].y + dy;
    int ate = (nx == env->food.x && ny == env->food.y);

    /* Wall collision. */
    if (nx < 0 || ny < 0 || nx >= env->cfg.width || ny >= env->cfg.height) {
        env->dead = 1;
        env->end_reason = END_WALL;
        env->steps++;
        *reward = r + env->cfg.reward_death;
        *done = 1;
        return;
    }

    /* Self collision. When we do not grow, the tail cell is vacated this tick,
     * so it does not count as an obstacle. */
    int limit = ate ? env->len : env->len - 1;
    for (int i = 0; i < limit; i++) {
        if (env->cells[i].x == nx && env->cells[i].y == ny) {
            env->dead = 1;
            env->end_reason = END_SELF;
            env->steps++;
            *reward = r + env->cfg.reward_death;
            *done = 1;
            return;
        }
    }

    Cell new_head;
    new_head.x = nx;
    new_head.y = ny;

    if (ate) {
        memmove(&env->cells[1], &env->cells[0], sizeof(Cell) * (size_t)env->len);
        env->len++;
        env->cells[0] = new_head;
        env->score++;
        env->steps_since_food = 0;
        r += env->cfg.reward_food;
        /* Eating always counts as progress, so reset the distance baseline. */
        spawn_food(env);
        rebuild_occupancy(env);
        env->prev_dist = env->won ? 0 : abs(env->food.x - nx) + abs(env->food.y - ny);
        env->steps++;
        if (env->won) {
            env->end_reason = END_WIN;
            r += env->cfg.reward_win;
            *reward = r;
            *done = 1;
            return;
        }
        *reward = r;
        *done = 0;
        return;
    }

    memmove(&env->cells[1], &env->cells[0], sizeof(Cell) * (size_t)(env->len - 1));
    env->cells[0] = new_head;
    env->steps++;
    env->steps_since_food++;

    int dist = abs(env->food.x - nx) + abs(env->food.y - ny);
    r += env->cfg.reward_closer * (float)(env->prev_dist - dist);
    env->prev_dist = dist;

    int max_steps = env->cfg.max_episode_steps > 0 ? env->cfg.max_episode_steps : 4 * env->area;
    *reward = r;
    *done = env->steps >= max_steps;
    if (*done) env->end_reason = END_TIMEOUT;
}

void env_observe(const Env *env, float *state) {
    memset(state, 0.0f, sizeof(float) * STATE_DIM);

    /* Relative directions: straight, right, left. */
    int rel[3] = {env->dir, (env->dir + 1) % 4, (env->dir + 3) % 4};
    for (int k = 0; k < 3; k++) {
        int dx, dy;
        step_dir(rel[k], &dx, &dy);
        int hx = env->cells[0].x + dx;
        int hy = env->cells[0].y + dy;
        int danger = 0;
        if (hx < 0 || hy < 0 || hx >= env->cfg.width || hy >= env->cfg.height) {
            danger = 1;
        } else {
            /* The tail moves away on the next tick unless we eat this step. */
            int limit = env->len - 1;
            for (int i = 0; i < limit; i++) {
                if (env->cells[i].x == hx && env->cells[i].y == hy) {
                    danger = 1;
                    break;
                }
            }
        }
        state[k] = danger ? 1.0f : 0.0f;
    }

    state[3 + env->dir] = 1.0f;

    int fdx = env->food.x - env->cells[0].x;
    int fdy = env->food.y - env->cells[0].y;
    state[7] = fdx > 0 ? 1.0f : 0.0f;
    state[8] = fdy > 0 ? 1.0f : 0.0f;
    state[9] = (float)fdx / (float)(env->cfg.width - 1);
    state[10] = (float)fdy / (float)(env->cfg.height - 1);

    float manhattan = (float)(abs(fdx) + abs(fdy));
    float max_dist = (float)(env->cfg.width + env->cfg.height - 2);
    state[11] = max_dist > 0.0f ? manhattan / max_dist : 0.0f;

    state[12] = (float)env->len / (float)env->area;

    float starve = (float)env->steps_since_food / (float)env->area;
    if (starve > 1.0f) starve = 1.0f;
    state[13] = starve;
}
