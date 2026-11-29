#include "port.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <conio.h>
#include <direct.h>
/* Windows 10+ console flag; older SDK headers do not define it. */
#ifndef ENABLE_VIRTUAL_TERMINAL_PROCESSING
#define ENABLE_VIRTUAL_TERMINAL_PROCESSING 0x0004
#endif
#else
#include <errno.h>
#include <pthread.h>
#include <sys/select.h>
#include <sys/stat.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#endif

volatile int port_interrupted = 0;

static void on_sigint(int sig) {
    (void)sig;
    port_interrupted = 1;
}

void port_install_sigint(void) { signal(SIGINT, on_sigint); }

int port_mkdir(const char *path) {
#ifdef _WIN32
    return _mkdir(path) == 0 ? 0 : -1;
#else
    return mkdir(path, 0755) == 0 ? 0 : -1;
#endif
}

/* Creates every missing directory above the given file path. */
int port_mkdir_parent(const char *file_path) {
    char buf[512];
    size_t n = strlen(file_path);
    if (n == 0 || n >= sizeof(buf)) return -1;
    memcpy(buf, file_path, n + 1);
    for (size_t i = 1; i < n; i++) {
        if (buf[i] == '/' || buf[i] == '\\') {
            buf[i] = '\0';
            if (buf[0] != '\0') port_mkdir(buf);
            buf[i] = file_path[i];
        }
    }
    return 0;
}

#ifdef _WIN32

struct PortMutex {
    CRITICAL_SECTION cs;
};

struct PortThread {
    HANDLE handle;
};

PortMutex *port_mutex_create(void) {
    PortMutex *m = (PortMutex *)malloc(sizeof(PortMutex));
    if (!m) return NULL;
    InitializeCriticalSection(&m->cs);
    return m;
}

void port_mutex_destroy(PortMutex *m) {
    if (!m) return;
    DeleteCriticalSection(&m->cs);
    free(m);
}

void port_mutex_lock(PortMutex *m) { EnterCriticalSection(&m->cs); }
void port_mutex_unlock(PortMutex *m) { LeaveCriticalSection(&m->cs); }

typedef struct {
    PortThreadFn fn;
    void *arg;
} WinThreadStart;

static DWORD WINAPI win_thread_entry(LPVOID p) {
    WinThreadStart s = *(WinThreadStart *)p;
    free(p);
    s.fn(s.arg);
    return 0;
}

PortThread *port_thread_start(PortThreadFn fn, void *arg) {
    PortThread *t = (PortThread *)malloc(sizeof(PortThread));
    WinThreadStart *s = (WinThreadStart *)malloc(sizeof(WinThreadStart));
    if (!t || !s) {
        free(t);
        free(s);
        return NULL;
    }
    s->fn = fn;
    s->arg = arg;
    t->handle = CreateThread(NULL, 0, win_thread_entry, s, 0, NULL);
    if (!t->handle) {
        free(t);
        free(s);
        return NULL;
    }
    return t;
}

void port_thread_join(PortThread *t) {
    if (!t) return;
    WaitForSingleObject(t->handle, INFINITE);
    CloseHandle(t->handle);
    free(t);
}

double port_now_seconds(void) {
    static LARGE_INTEGER freq;
    static int init = 0;
    LARGE_INTEGER now;
    if (!init) {
        QueryPerformanceFrequency(&freq);
        init = 1;
    }
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart / (double)freq.QuadPart;
}

void port_sleep_ms(unsigned ms) { Sleep(ms); }

int port_getch(void) {
    if (!_kbhit()) return -1;
    return _getch();
}

static HANDLE win_stdin = INVALID_HANDLE_VALUE;
static DWORD win_old_in_mode = 0;
static HANDLE win_stdout = INVALID_HANDLE_VALUE;
static DWORD win_old_out_mode = 0;
static int ansi_enabled = 0;

void port_terminal_raw(int enable) {
    if (enable) {
        if (win_stdin == INVALID_HANDLE_VALUE) {
            win_stdin = GetStdHandle(STD_INPUT_HANDLE);
            GetConsoleMode(win_stdin, &win_old_in_mode);
        }
        DWORD mode = win_old_in_mode;
        /* Disable line input, echo, and quick-edit mouse selection. */
        mode &= ~(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_PROCESSED_INPUT);
        SetConsoleMode(win_stdin, mode);
    } else if (win_stdin != INVALID_HANDLE_VALUE) {
        SetConsoleMode(win_stdin, win_old_in_mode);
        win_stdin = INVALID_HANDLE_VALUE;
    }
}

static void ensure_ansi(void) {
    if (ansi_enabled) return;
    ansi_enabled = 1;
    win_stdout = GetStdHandle(STD_OUTPUT_HANDLE);
    if (GetConsoleMode(win_stdout, &win_old_out_mode)) {
        DWORD mode = win_old_out_mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
        SetConsoleMode(win_stdout, mode);
    }
    /* The console may be redirected to a file; streams are still writable. */
}

void port_alt_screen(int enable) {
    ensure_ansi();
    fputs(enable ? "\x1b[?1049h\x1b[?25l" : "\x1b[?1049l\x1b[?25h", stdout);
    fflush(stdout);
}

void port_cursor_home(void) {
    fputs("\x1b[H", stdout);
}

#else /* POSIX */

struct PortMutex {
    pthread_mutex_t m;
};

struct PortThread {
    pthread_t tid;
};

PortMutex *port_mutex_create(void) {
    PortMutex *m = (PortMutex *)malloc(sizeof(PortMutex));
    if (!m) return NULL;
    if (pthread_mutex_init(&m->m, NULL) != 0) {
        free(m);
        return NULL;
    }
    return m;
}

void port_mutex_destroy(PortMutex *m) {
    if (!m) return;
    pthread_mutex_destroy(&m->m);
    free(m);
}

void port_mutex_lock(PortMutex *m) { pthread_mutex_lock(&m->m); }
void port_mutex_unlock(PortMutex *m) { pthread_mutex_unlock(&m->m); }

typedef struct {
    PortThreadFn fn;
    void *arg;
} PosixThreadStart;

static void *posix_thread_entry(void *p) {
    PosixThreadStart s = *(PosixThreadStart *)p;
    free(p);
    s.fn(s.arg);
    return NULL;
}

PortThread *port_thread_start(PortThreadFn fn, void *arg) {
    PortThread *t = (PortThread *)malloc(sizeof(PortThread));
    PosixThreadStart *s = (PosixThreadStart *)malloc(sizeof(PosixThreadStart));
    if (!t || !s) {
        free(t);
        free(s);
        return NULL;
    }
    s->fn = fn;
    s->arg = arg;
    if (pthread_create(&t->tid, NULL, posix_thread_entry, s) != 0) {
        free(t);
        free(s);
        return NULL;
    }
    return t;
}

void port_thread_join(PortThread *t) {
    if (!t) return;
    pthread_join(t->tid, NULL);
    free(t);
}

double port_now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void port_sleep_ms(unsigned ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000u;
    ts.tv_nsec = (long)(ms % 1000u) * 1000000L;
    nanosleep(&ts, NULL);
}

int port_getch(void) {
    fd_set rfds;
    struct timeval tv;
    unsigned char c;
    ssize_t n;
    FD_ZERO(&rfds);
    FD_SET(STDIN_FILENO, &rfds);
    tv.tv_sec = 0;
    tv.tv_usec = 0;
    if (select(STDIN_FILENO + 1, &rfds, NULL, NULL, &tv) <= 0) return -1;
    n = read(STDIN_FILENO, &c, 1);
    if (n != 1) return -1;
    if (c == 27) return 'q'; /* Esc doubles as quit for simplicity */
    return (int)c;
}

static struct termios saved_tio;
static int tio_saved = 0;

void port_terminal_raw(int enable) {
    struct termios tio;
    if (enable) {
        if (!isatty(STDIN_FILENO)) return;
        tcgetattr(STDIN_FILENO, &saved_tio);
        tio_saved = 1;
        tio = saved_tio;
        tio.c_lflag &= ~(ICANON | ECHO);
        tio.c_cc[VMIN] = 0;
        tio.c_cc[VTIME] = 0;
        tcsetattr(STDIN_FILENO, TCSANOW, &tio);
    } else if (tio_saved) {
        tcsetattr(STDIN_FILENO, TCSANOW, &saved_tio);
        tio_saved = 0;
    }
}

void port_alt_screen(int enable) {
    fputs(enable ? "\x1b[?1049h\x1b[?25l" : "\x1b[?1049l\x1b[?25h", stdout);
    fflush(stdout);
}

void port_cursor_home(void) { fputs("\x1b[H", stdout); }

#endif
