CC ?= gcc
CFLAGS ?= -O3 -std=c99 -Wall -Wextra -Werror -Icore/include -Icore/src
LDFLAGS ?= -lm

CORE_SRCS = \
	core/src/hl_tokenizer.c \
	core/src/hl_vector.c \
	core/src/hl_bm25.c \
	core/src/hl_filter.c \
	core/src/hl_ivf.c \
	core/src/hl_storage.c \
	core/src/hl_engine.c

.PHONY: all test test-asan test-single-header clean

all: test

test: $(CORE_SRCS) core/tests/test_core.c
	$(CC) $(CFLAGS) -o test_core $(CORE_SRCS) core/tests/test_core.c $(LDFLAGS)
	./test_core

test-asan: $(CORE_SRCS) core/tests/test_core.c
	$(CC) -O1 -g -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined -Icore/include -Icore/src \
		-o test_core_asan $(CORE_SRCS) core/tests/test_core.c $(LDFLAGS)
	./test_core_asan

test-single-header: single_include/hybrilite.h core/tests/test_core.c
	$(CC) -O3 -std=c99 -Wall -Wextra -Werror -DHYBRILITE_IMPLEMENTATION -Isingle_include \
		-o test_single core/tests/test_core.c $(LDFLAGS)
	./test_single

clean:
	rm -f test_core test_core.exe test_core_asan test_single test_single.exe
