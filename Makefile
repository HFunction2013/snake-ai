CC ?= gcc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -D__USE_MINGW_ANSI_STDIO=1 -D_POSIX_C_SOURCE=200809L
EXTRA_CFLAGS ?=
LIBS ?= -lm

ifeq ($(OS),Windows_NT)
EXE := .exe
endif

BIN := snake-ai$(EXE)
TEST_BIN := test_runner$(EXE)
SRCS := $(wildcard src/*.c)
TEST_SRCS := $(filter-out src/main.c,$(SRCS))

.PHONY: all test cuda clean

all:
	$(CC) $(CFLAGS) $(EXTRA_CFLAGS) -Isrc $(SRCS) -o $(BIN) $(LIBS)

test:
	$(CC) $(CFLAGS) $(EXTRA_CFLAGS) -Isrc $(TEST_SRCS) tests/test_main.c -o $(TEST_BIN) $(LIBS)
	./$(TEST_BIN)

# GPU build needs nvcc and Unix shell tooling; see the script for details.
cuda:
	sh scripts/build_cuda.sh

clean:
	-rm -f $(BIN) $(TEST_BIN)
	-rm -rf build
