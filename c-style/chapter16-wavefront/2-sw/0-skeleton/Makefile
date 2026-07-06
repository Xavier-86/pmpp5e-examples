CXX=/usr/local/cuda/bin/nvcc
LIB=-L/usr/lib/ -L/usr/local/cuda/lib64 -lm
INC=-I/usr/local/cuda/include

CXX_FLAGS=-std=c++11 --diag-suppress=68

DEP=main.cu kernel.cu 
SRC=main.cu kernel.cu 
EXE=sw

all:
	$(CXX) $(CXX_FLAGS) -rdc=true $(LIB) $(INC) $(SRC) -o $(EXE) 

clean:
	rm -f $(EXE)
