CXX := g++
CXXFLAGS := -Wall -Wextra -Werror -pedantic -std=c++20 -fopenmp
CPPFLAGS := -Isrc
# RELEASEFLAGS := -O3
RELEASEFLAGS := -g

# Source layout
SRC_DIR := src
SRCS := $(SRC_DIR)/sim.cpp
HEADERS := $(SRC_DIR)/io.h $(SRC_DIR)/collision.h $(SRC_DIR)/sim_validator.h

# Object files
OBJS := $(SRCS:.cpp=.o)

.PHONY: all clean

all: sim

# Build rules
$(SRC_DIR)/%.o: $(SRC_DIR)/%.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(RELEASEFLAGS) -c $< -o $@

sim: $(OBJS) $(VALIDATOR_OBJ)
	$(CXX) $(CXXFLAGS) $(RELEASEFLAGS) -o $@ $^

# Build validator static library (optional)
$(VALIDATOR_OBJ): $(VALIDATOR_SRC) $(SRC_DIR)/sim_validator.h $(HEADERS)
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(RELEASEFLAGS) -c $< -o $@

$(VALIDATOR_LIB): $(VALIDATOR_OBJ)
	ar rcs $@ $^

clean:
	$(RM) $(OBJS) $(VALIDATOR_OBJ) $(VALIDATOR_LIB) sim
