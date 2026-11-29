/* ANSI terminal renderer. One frame is composed into a single buffer so the
 * terminal receives one write per tick and does not flicker. */
#ifndef SNAKE_RENDER_H
#define SNAKE_RENDER_H

#include "env.h"

typedef struct {
    int width;
    int height;
    int color;
    char *buf;
    size_t cap;
} Renderer;

void render_init(Renderer *r, int width, int height, int color);
void render_free(Renderer *r);
/* Composes the frame; returns the buffer (NUL terminated). */
const char *render_frame(Renderer *r, const Env *env, const char *hud);
/* Home the cursor and repaint. */
void render_flush(const Renderer *r);

#endif /* SNAKE_RENDER_H */
