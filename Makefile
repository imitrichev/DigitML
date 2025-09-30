:WARNINGS = -pedantic -Wall -Wextra -Wcast-align -Wcast-qual -Wformat=2\
 -Winit-self -Wmissing-declarations -Wredundant-decls -Wshadow\
 -Wstrict-overflow=5 -Wswitch-default -Wundef

FLAGS = $(WARNINGS) -std=c++11

SRC = src/main.cpp

DigitML:
	g++ $(FLAGS) -Ofast $(SRC) -I include -o DigitML

run: DigitML
	./DigitML

test:
	g++ $(FLAGS) -DTESTS -Ofast $(SRC) -I include -o DigitML -lgtest -lpthread

test-run: test
	./DigitML

.PHONY: run test-run