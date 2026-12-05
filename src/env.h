/* Snake game environment: rules, observation encoding, reward shaping. */
#ifndef SNAKE_ENV_H
#define SNAKE_ENV_H

#include <stddef.h>

/* Observation layout, all values in [0,1] except the two signed deltas.
 *   0..2  danger straight / right / left one step ahead
 *   3..6  heading one-hot (up, right, down, left)
 *   7..8  sign(food_dx), sign(food_dy)
 *   9..10 normalized food_dx, food_dy in [-1,1]
 *   11    normalized manhattan distance to food in [0,1]
 *   12    snake length / board area
 *   13    steps since last food / board area (capped at 1)
 *   14..17 wall proximity: left, right, up, down distance to edge, normalized
 *   18..20 danger straight / right / left two steps ahead
 *   21    free-space ratio reachable from the head (flood fill)
 *   22..24 open-neighbor count after the candidate move, straight/right/left
 *   25..27 reachable free-space ratio after the candidate move
 *   28..31 ray distance to body or wall, up/right/down/left, normalized
 */
#define STATE_DIM 36

typedef enum { ACT_UP = 0, ACT_RIGHT = 1, ACT_DOWN = 2, ACT_LEFT = 3 } Action;
#define ACTION_COUNT 4

typedef enum {
    END_NONE = 0,
    END_WALL = 1,
    END_SELF = 2,
    END_WIN = 3,
    END_TIMEOUT = 4
} EnvEnd;

/* Terminals use Unicode block glyphs; keep the ASCII switch for dumb terminals. */
typedef struct {
    int width;
    int height;
    int max_episode_steps; /* <=0 means auto: 4 * area */
    /* Reward shaping knobs. */
    float reward_food;
    float reward_death;
    float reward_step;
    float reward_closer; /* scaled by the manhattan distance delta */
    float reward_space; /* scaled by the reachable free-space ratio delta */
    float reward_win;
} EnvCfg;

typedef struct {
    int x;
    int y;
} Cell;

typedef struct {
    EnvCfg cfg;
    int area;
    Cell *cells;      /* cells[0] head .. cells[-1] tail */
    int len;
    Cell food;
    int dir;
    int steps;
    int steps_since_food;
    int score;
    int dead;
    int won;
    int end_reason;
    int prev_dist;
    float prev_free;
    unsigned rng;
    unsigned char *occupied;
} Env;

void env_cfg_default(EnvCfg *cfg, int width, int height);
void env_init(Env *env, const EnvCfg *cfg, unsigned seed);
void env_free(Env *env);
void env_reset(Env *env);
/* Applies the action (opposite direction is ignored), advances one tick. */
void env_step(Env *env, int action, float *reward, int *done);
void env_observe(const Env *env, float *state);
int env_action_is_valid(const Env *env, int action);
int env_area(const Env *env);

#endif /* SNAKE_ENV_H */
