# Build the QPU runtime: qrt_cli (command line tool) and libqrt.so (shared library).
#
#   make              build qrt_cli and libqrt.so
#   make qrt_cli      build only the command line tool (all that run_mnv2.py needs)
#   make clean
#
# Needs gcc and the usual libc headers. Nothing else (no VideoCore userland, no Python).
# The flags are the ones the runtime was developed with; if a newer compiler warns on
# something and you only want it to build, run "make WERROR=".

CC      = gcc
WERROR  = -Werror
CFLAGS  = -std=gnu11 -O2 -Wall -Wextra $(WERROR)

LIB_SRC = qrt.c qrt_net.c qrt_vc4.c
CLI_SRC = qrt_cli.c
HEADERS = $(wildcard *.h)

OBJ     = $(LIB_SRC:.c=.o) $(CLI_SRC:.c=.o)
PIC_OBJ = $(LIB_SRC:.c=.pic.o) $(CLI_SRC:.c=.pic.o)

.PHONY: all clean
all: qrt_cli libqrt.so

# The command line tool (has its own main()).
qrt_cli: $(OBJ)
	$(CC) $(CFLAGS) -o $@ $^

# The shared library. qrt_cli.c is included too (qrt_cli_main), without main().
libqrt.so: $(PIC_OBJ)
	$(CC) $(CFLAGS) -shared -o $@ $^

%.o: %.c $(HEADERS)
	$(CC) $(CFLAGS) -c -o $@ $<

%.pic.o: %.c $(HEADERS)
	$(CC) $(CFLAGS) -fPIC -DQRT_CLI_NO_MAIN -c -o $@ $<

clean:
	rm -f qrt_cli libqrt.so *.o
