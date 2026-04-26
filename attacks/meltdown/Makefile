CC = gcc
CFLAGS = -O0 -msse2 -Wall -Wextra
TARGET = meltdown

all: $(TARGET)

$(TARGET): meltdown.c
	$(CC) $(CFLAGS) -o $(TARGET) meltdown.c

clean:
	rm -f $(TARGET)

.PHONY: all clean
