#include "port.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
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

int port_hardware_threads(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? (int)si.dwNumberOfProcessors : 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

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

struct PortPool {
    CRITICAL_SECTION cs;
    HANDLE *work;   /* per-worker auto-reset events */
    HANDLE done;     /* manual-reset event, signaled when all chunks finish */
    HANDLE *threads;
    int n;
    PortPoolFn fn;
    void *arg;
    int items;
    int gen;
    int done_count;
    int stop;
    int ready;
};

typedef struct {
    PortPool *pool;
    int tid;
} WinPoolArg;

static DWORD WINAPI pool_worker_win(LPVOID pv) {
    WinPoolArg *a = (WinPoolArg *)pv;
    PortPool *pool = a->pool;
    int tid = a->tid;
    free(a);

    for (;;) {
        WaitForSingleObject(pool->work[tid], INFINITE);
        EnterCriticalSection(&pool->cs);
        if (pool->stop) {
            LeaveCriticalSection(&pool->cs);
            break;
        }
        if (!pool->ready) {
            LeaveCriticalSection(&pool->cs);
            continue;
        }
        PortPoolFn fn = pool->fn;
        void *fnarg = pool->arg;
        int items = pool->items;
        LeaveCriticalSection(&pool->cs);

        int begin = tid * items / pool->n;
        int end = (tid + 1) * items / pool->n;
        fn(fnarg, tid, begin, end);

        EnterCriticalSection(&pool->cs);
        pool->done_count++;
        if (pool->done_count == pool->n) SetEvent(pool->done);
        LeaveCriticalSection(&pool->cs);
    }
    return 0;
}

PortPool *port_pool_create(int threads) {
    if (threads < 1) threads = 1;
    PortPool *p = (PortPool *)calloc(1, sizeof(PortPool));
    if (!p) return NULL;
    InitializeCriticalSection(&p->cs);
    p->n = threads;
    p->threads = (HANDLE *)malloc(sizeof(HANDLE) * (size_t)threads);
    p->work = (HANDLE *)malloc(sizeof(HANDLE) * (size_t)threads);
    if (!p->threads || !p->work) {
        free(p->threads); free(p->work);
        DeleteCriticalSection(&p->cs); free(p);
        return NULL;
    }
    p->done = CreateEvent(NULL, TRUE, FALSE, NULL);
    for (int i = 0; i < threads; i++) {
        p->work[i] = CreateEvent(NULL, FALSE, FALSE, NULL);
        WinPoolArg *a = (WinPoolArg *)malloc(sizeof(WinPoolArg));
        if (!a || !p->work[i]) break;
        a->pool = p;
        a->tid = i;
        p->threads[i] = CreateThread(NULL, 0, pool_worker_win, a, 0, NULL);
        if (!p->threads[i]) { free(a); break; }
    }
    return p;
}

void port_pool_destroy(PortPool *p) {
    if (!p) return;
    EnterCriticalSection(&p->cs);
    p->stop = 1;
    LeaveCriticalSection(&p->cs);
    for (int i = 0; i < p->n; i++) {
        if (p->work) SetEvent(p->work[i]);
    }
    for (int i = 0; i < p->n; i++) {
        if (p->threads && p->threads[i]) {
            WaitForSingleObject(p->threads[i], INFINITE);
            CloseHandle(p->threads[i]);
        }
    }
    if (p->done) CloseHandle(p->done);
    for (int i = 0; i < p->n; i++) {
        if (p->work && p->work[i]) CloseHandle(p->work[i]);
    }
    free(p->work);
    free(p->threads);
    DeleteCriticalSection(&p->cs);
    free(p);
}

void port_pool_parallel(PortPool *p, PortPoolFn fn, void *arg, int items) {
    if (!p) return;
    if (p->n <= 1 || items <= 0) {
        if (fn) fn(arg, 0, 0, items);
        return;
    }
    EnterCriticalSection(&p->cs);
    p->fn = fn;
    p->arg = arg;
    p->items = items;
    p->done_count = 0;
    p->ready = 1;
    p->gen++;
    LeaveCriticalSection(&p->cs);

    ResetEvent(p->done);
    for (int i = 0; i < p->n; i++) SetEvent(p->work[i]);
    WaitForSingleObject(p->done, INFINITE);
}

int port_pool_threads(PortPool *p) { return p ? p->n : 0; }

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

struct PortPool {
    pthread_mutex_t m;
    pthread_cond_t work_cond;
    pthread_cond_t done_cond;
    pthread_t *threads;
    int n;
    PortPoolFn fn;
    void *arg;
    int items;
    int gen;
    int done_count;
    int stop;
    int ready;
};

typedef struct {
    PortPool *pool;
    int tid;
} PosixPoolArg;

static void *pool_worker_posix(void *p) {
    PosixPoolArg *a = (PosixPoolArg *)p;
    PortPool *pool = a->pool;
    int tid = a->tid;
    free(a);

    pthread_mutex_lock(&pool->m);
    int last_gen = -1;
    while (!pool->stop) {
        while (!pool->stop && (!pool->ready || pool->gen == last_gen))
            pthread_cond_wait(&pool->work_cond, &pool->m);
        if (pool->stop) break;
        PortPoolFn fn = pool->fn;
        void *fnarg = pool->arg;
        int items = pool->items;
        int gen = pool->gen;
        pthread_mutex_unlock(&pool->m);

        int begin = tid * items / pool->n;
        int end = (tid + 1) * items / pool->n;
        fn(fnarg, tid, begin, end);

        pthread_mutex_lock(&pool->m);
        pool->done_count++;
        last_gen = gen;
        if (pool->done_count == pool->n) pthread_cond_signal(&pool->done_cond);
    }
    pthread_mutex_unlock(&pool->m);
    return NULL;
}

PortPool *port_pool_create(int threads) {
    if (threads < 1) threads = 1;
    PortPool *p = (PortPool *)calloc(1, sizeof(PortPool));
    if (!p) return NULL;
    if (pthread_mutex_init(&p->m, NULL) != 0) { free(p); return NULL; }
    pthread_cond_init(&p->work_cond, NULL);
    pthread_cond_init(&p->done_cond, NULL);
    p->n = threads;
    p->threads = (pthread_t *)malloc(sizeof(pthread_t) * (size_t)threads);
    if (!p->threads) { port_pool_destroy(p); return NULL; }
    for (int i = 0; i < threads; i++) {
        PosixPoolArg *a = (PosixPoolArg *)malloc(sizeof(PosixPoolArg));
        if (!a) break;
        a->pool = p;
        a->tid = i;
        if (pthread_create(&p->threads[i], NULL, pool_worker_posix, a) != 0) {
            free(a);
            break;
        }
    }
    return p;
}

void port_pool_destroy(PortPool *p) {
    if (!p) return;
    pthread_mutex_lock(&p->m);
    p->stop = 1;
    pthread_cond_broadcast(&p->work_cond);
    pthread_mutex_unlock(&p->m);
    for (int i = 0; i < p->n; i++) {
        if (p->threads) pthread_join(p->threads[i], NULL);
    }
    free(p->threads);
    pthread_cond_destroy(&p->work_cond);
    pthread_cond_destroy(&p->done_cond);
    pthread_mutex_destroy(&p->m);
    free(p);
}

void port_pool_parallel(PortPool *p, PortPoolFn fn, void *arg, int items) {
    if (!p) return;
    if (p->n <= 1 || items <= 0) {
        if (fn) fn(arg, 0, 0, items);
        return;
    }
    pthread_mutex_lock(&p->m);
    p->fn = fn;
    p->arg = arg;
    p->items = items;
    p->done_count = 0;
    p->ready = 1;
    p->gen++;
    pthread_cond_broadcast(&p->work_cond);
    while (p->done_count < p->n) pthread_cond_wait(&p->done_cond, &p->m);
    pthread_mutex_unlock(&p->m);
}

int port_pool_threads(PortPool *p) { return p ? p->n : 0; }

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
