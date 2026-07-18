CXX ?= g++
TARGET := lane_warning
SOURCES := main.cpp LaneDetector.cpp
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wpedantic
OPENCV_FLAGS := $(shell pkg-config --cflags --libs opencv4)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SOURCES) LaneDetector.h
	$(CXX) $(CXXFLAGS) $(SOURCES) -o $@ $(OPENCV_FLAGS)

clean:
	rm -f $(TARGET)
