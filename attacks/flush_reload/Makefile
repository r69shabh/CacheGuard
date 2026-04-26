CC = gcc
CFLAGS = -O0 -msse2 -Wall -Wextra
TARGET = flush_reload

all: $(TARGET)

$(TARGET): flush_reload.c
	$(CC) $(CFLAGS) -o $(TARGET) flush_reload.c

clean:
	rm -f $(TARGET)

.PHONY: all clean
