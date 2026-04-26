CC = gcc
CFLAGS = -O0 -Wall -Wextra
TARGET = prime_probe

all: $(TARGET)

$(TARGET): prime_probe.c
	$(CC) $(CFLAGS) -o $(TARGET) prime_probe.c

clean:
	rm -f $(TARGET)

.PHONY: all clean
