CC = gcc
CFLAGS = -O0 -msse2 -Wall -Wextra
TARGET = flush_flush

all: $(TARGET)

$(TARGET): flush_flush.c
	$(CC) $(CFLAGS) -o $(TARGET) flush_flush.c

clean:
	rm -f $(TARGET)

.PHONY: all clean
