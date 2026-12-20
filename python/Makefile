# Optional C++14 backend. The default serial build also works with Apple Clang.
CXX ?= c++
INDEX_FLAGS = -std=c++14 -O3 -fPIC -fno-fast-math -ffp-contract=off
ifeq ($(OPENMP),1)
INDEX_FLAGS += -fopenmp
endif

.PHONY: all test
all: LOCAL__gap_index.so

LOCAL__gap_index.so: gap_index.cpp Makefile
	$(CXX) $(CXXFLAGS) $(INDEX_FLAGS) -shared $< -o $@

test: all
	python3 -m unittest -v test_gap_index
