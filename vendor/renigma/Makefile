CC       ?= gcc
CFLAGS   := -std=c11 -O3 -mavx2 -mfma -fPIC -Wall -Wextra -Werror -fstack-usage -Iinclude
LDFLAGS  := -shared
LIBS     := -lm

SRCS     := src/renigma_adaptive_v4.c src/orbitlock_cislunar_v6.c src/veriseam_gate_v3.c
OBJS     := $(SRCS:.c=.o)
SHARED   := librenigma_v4.so
STATIC   := librenigma_v4.a

.PHONY: all clean check_symbols asan_test

all: $(SHARED) $(STATIC)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

$(SHARED): $(OBJS)
	$(CC) $(LDFLAGS) -o $@ $(OBJS) $(LIBS)

$(STATIC): $(OBJS)
	ar rcs $@ $(OBJS)

check_symbols: $(SHARED)
	@echo "=== Checking dynamic undefined symbols (asserting 0 heap/stdio calls) ==="
	@if nm -u $(SHARED) | grep -E '(malloc|calloc|realloc|free|printf|fprintf|fopen)'; then \
		echo "ERROR: Forbidden heap or stdio symbol detected!"; exit 1; \
	else \
		echo "PASS: Zero dynamic heap & zero stdio symbols in $(SHARED)"; \
	fi

clean:
	rm -f src/*.o src/*.su $(SHARED) $(STATIC)
