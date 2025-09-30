WARNINGS = -pedantic -Wall -Wextra -Wcast-align -Wcast-qual -Wformat=2\
 -Winit-self -Wmissing-declarations -Wredundant-decls -Wshadow\
 -Wstrict-overflow=5 -Wswitch-default -Wundef

FLAGS = $(WARNINGS) -std=c++17

SRC = src/main.cpp

# Основная программа
DigitML:
	g++ $(FLAGS) -Ofast $(SRC) -I include -o DigitML

run: DigitML
	./DigitML

test:
	g++ $(FLAGS) -DTESTS -Ofast $(SRC) -I include -o DigitML_test -lgtest -lgtest_main -lpthread

test-run: test
	./DigitML_test

.PHONY: run test-run