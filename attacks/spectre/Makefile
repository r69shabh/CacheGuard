CC = gcc
CFLAGS = -O0 -msse2 -Wall -Wextra
TARGETS = spectre_v1 spectre_v2

all: $(TARGETS)

spectre_v1: spectre_v1.c
	$(CC) $(CFLAGS) -o spectre_v1 spectre_v1.c

spectre_v2: spectre_v2.c
	$(CC) $(CFLAGS) -o spectre_v2 spectre_v2.c

clean:
	rm -f $(TARGETS)

.PHONY: all clean
