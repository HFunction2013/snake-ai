#include "env.h"
#include "rng.h"

#include <stdlib.h>
#include <string.h>

void env_cfg_default(EnvCfg *cfg, int width, int height) {
    cfg->width = width;
    cfg->height = height;
    cfg->max_episode_steps = 0;
    cfg->reward_food = 10.0f;
    cfg->reward_death = -15.0f;
    cfg->reward_step = -0.002f;
    cfg->reward_closer = 0.05f;
    cfg->reward_space = 0.05f;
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

static void step_dir(int dir, int *dx, int *dy);
static void build_blocked(const Env *env, unsigned char *blocked);
static int bfs_count(const Env *env, const unsigned char *blocked, int sx, int sy);
static float free_ratio(const Env *env);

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
    int w = env->cfg.width;
    int h = env->cfg.height;

    if (w < 6 || h < 6) {
        /* Tiny boards: keep the classic centered horizontal start. */
        int cx = w / 2, cy = h / 2;
        env->len = 3;
        env->cells[0].x = cx; env->cells[0].y = cy;
        env->cells[1].x = cx - 1; env->cells[1].y = cy;
        env->cells[2].x = cx - 2; env->cells[2].y = cy;
        env->dir = ACT_RIGHT;
    } else {
        /* Random head position and heading every episode. Keep a two-cell margin
         * so the two tail segments placed behind the head stay inside the board. */
        int hx = 2 + rng_int(&env->rng, w - 4);
        int hy = 2 + rng_int(&env->rng, h - 4);
        int dir = rng_int(&env->rng, 4);
        int dx, dy;
        step_dir(dir, &dx, &dy);
        env->len = 3;
        env->cells[0].x = hx; env->cells[0].y = hy;
        env->cells[1].x = hx - dx; env->cells[1].y = hy - dy;
        env->cells[2].x = hx - 2 * dx; env->cells[2].y = hy - 2 * dy;
        env->dir = dir;
    }
    env->steps = 0;
    env->steps_since_food = 0;
    env->score = 0;
    env->dead = 0;
    env->won = 0;
    env->end_reason = END_NONE;
    spawn_food(env);
    rebuild_occupancy(env);
    env->prev_dist = abs(env->food.x - env->cells[0].x) + abs(env->food.y - env->cells[0].y);
    env->prev_free = free_ratio(env);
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

/* Reachable free-space ratio from the current head, for retention shaping. */
static float free_ratio(const Env *env) {
    unsigned char blocked[4096];
    build_blocked(env, blocked);
    int c = bfs_count(env, blocked, env->cells[0].x, env->cells[0].y);
    return env->area > 0 ? (float)c / (float)env->area : 0.0f;
}

void env_step(Env *env, int action, float *reward, int *done) {
    float r = env->cfg.reward_step;
    float free_before = env->prev_free;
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
        float free_after = free_ratio(env);
        r += env->cfg.reward_space * (free_after - free_before);
        env->prev_free = free_after;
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
    rebuild_occupancy(env);

    int dist = abs(env->food.x - nx) + abs(env->food.y - ny);
    r += env->cfg.reward_closer * (float)(env->prev_dist - dist);
    float free_after = free_ratio(env);
    r += env->cfg.reward_space * (free_after - free_before);
    env->prev_free = free_after;
    env->prev_dist = dist;

    int max_steps = env->cfg.max_episode_steps > 0 ? env->cfg.max_episode_steps : 8 * env->area;
    *reward = r;
    *done = env->steps >= max_steps;
    if (*done) env->end_reason = END_TIMEOUT;
}

static int cell_blocked(const Env *env, int x, int y) {
    if (x < 0 || y < 0 || x >= env->cfg.width || y >= env->cfg.height) return 1;
    /* The tail cell vacates this tick unless we eat, so it is not an obstacle. */
    int limit = env->len - 1;
    for (int i = 0; i < limit; i++) {
        if (env->cells[i].x == x && env->cells[i].y == y) return 1;
    }
    return 0;
}

/* Build the occupancy mask for reachability checks; the tail cell vacates this
 * tick unless the snake eats, so it counts as free. */
static void build_blocked(const Env *env, unsigned char *blocked) {
    int area = env->area > 4096 ? 4096 : env->area;
    memcpy(blocked, env->occupied, (size_t)area);
    if (env->len > 0) {
        blocked[idx(env, env->cells[env->len - 1].x, env->cells[env->len - 1].y)] = 0;
    }
}

/* BFS over free cells from an arbitrary starting cell; returns reachable count. */
static int bfs_count(const Env *env, const unsigned char *blocked, int sx, int sy) {
    if (env->area > 4096) return env->area;
    if (sx < 0 || sy < 0 || sx >= env->cfg.width || sy >= env->cfg.height) return 0;
    int start = idx(env, sx, sy);
    if (blocked[start]) return 0;
    unsigned char visited[4096];
    int queue[4096];
    memset(visited, 0, (size_t)env->area);
    int qh = 0, qt = 0, count = 0;
    visited[start] = 1;
    queue[qt++] = start;
    while (qh < qt) {
        int cur = queue[qh++];
        count++;
        int cx = cur % env->cfg.width;
        int cy = cur / env->cfg.width;
        int nx[4] = {cx - 1, cx + 1, cx, cx};
        int ny[4] = {cy, cy, cy - 1, cy + 1};
        for (int k = 0; k < 4; k++) {
            int x = nx[k], y = ny[k];
            if (x < 0 || y < 0 || x >= env->cfg.width || y >= env->cfg.height) continue;
            int ni = idx(env, x, y);
            if (blocked[ni] || visited[ni]) continue;
            visited[ni] = 1;
            queue[qt++] = ni;
        }
    }
    return count;
}

static int open_neighbors(const Env *env, const unsigned char *blocked, int x, int y) {
    int nx[4] = {x - 1, x + 1, x, x};
    int ny[4] = {y, y, y - 1, y + 1};
    int count = 0;
    for (int k = 0; k < 4; k++) {
        int ax = nx[k], ay = ny[k];
        if (ax < 0 || ay < 0 || ax >= env->cfg.width || ay >= env->cfg.height) continue;
        if (!blocked[idx(env, ax, ay)]) count++;
    }
    return count;
}

/* Distance to the nearest wall or body segment along an absolute ray. */
static int ray_distance(const Env *env, int dir) {
    int dx, dy;
    step_dir(dir, &dx, &dy);
    int x = env->cells[0].x + dx;
    int y = env->cells[0].y + dy;
    int dist = 0;
    while (x >= 0 && y >= 0 && x < env->cfg.width && y < env->cfg.height) {
        dist++;
        if (cell_blocked(env, x, y)) return dist;
        x += dx;
        y += dy;
    }
    return dist + 1; /* wall itself */
}

void env_observe(const Env *env, float *state) {
    memset(state, 0.0f, sizeof(float) * STATE_DIM);

    unsigned char blocked[4096];
    build_blocked(env, blocked);

    /* Relative directions: straight, right, left. */
    int rel[3] = {env->dir, (env->dir + 1) % 4, (env->dir + 3) % 4};
    for (int k = 0; k < 3; k++) {
        int dx, dy;
        step_dir(rel[k], &dx, &dy);
        int hx = env->cells[0].x + dx;
        int hy = env->cells[0].y + dy;
        state[k] = cell_blocked(env, hx, hy) ? 1.0f : 0.0f;
        /* Two steps ahead: only meaningful when the first cell is open. */
        int x2 = hx + dx, y2 = hy + dy;
        state[18 + k] = (!state[k] && cell_blocked(env, x2, y2)) ? 1.0f : 0.0f;
        /* Escape-route features after taking this candidate move. */
        if (state[k]) {
            state[22 + k] = 0.0f;
            state[25 + k] = 0.0f;
        } else {
            state[22 + k] = (float)open_neighbors(env, blocked, hx, hy) / 4.0f;
            state[25 + k] = (float)bfs_count(env, blocked, hx, hy) / (float)env->area;
        }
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

    /* Wall proximity, normalized so 1 means pressed against the edge. */
    int hx = env->cells[0].x, hy = env->cells[0].y;
    float wden = (float)(env->cfg.width - 1);
    float hden = (float)(env->cfg.height - 1);
    state[14] = wden > 0.0f ? (float)hx / wden : 0.0f;
    state[15] = wden > 0.0f ? (float)(env->cfg.width - 1 - hx) / wden : 0.0f;
    state[16] = hden > 0.0f ? (float)hy / hden : 0.0f;
    state[17] = hden > 0.0f ? (float)(env->cfg.height - 1 - hy) / hden : 0.0f;

    state[21] = env->area > 0 ? (float)bfs_count(env, blocked, hx, hy) / (float)env->area : 0.0f;

    /* Ray distance to body or wall, absolute up/right/down/left, normalized. */
    float ray_den = (float)(env->cfg.width > env->cfg.height ? env->cfg.width : env->cfg.height);
    for (int d = 0; d < 4; d++) {
        state[28 + d] = ray_den > 0.0f ? (float)ray_distance(env, d) / ray_den : 0.0f;
    }
}
