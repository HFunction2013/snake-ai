/* Play back a trained checkpoint in the terminal (greedy policy). */
#ifndef SNAKE_PLAY_H
#define SNAKE_PLAY_H

#include "config.h"

int play_run(Config *cfg);
/* Manual play: steer with WASD, no model involved. */
int human_run(Config *cfg);

#endif /* SNAKE_PLAY_H */
