
CXX=nvcc

LIB=-L/usr/lib/ -L/usr/local/cuda/lib64 -lm 
INC=-I/usr/local/cuda/include

DEP=main.cu kernel.cu 
SRC=main.cu kernel.cu
EXE=llm

all:
	$(CXX) $(CXX_FLAGS) $(SRC) $(LIB) $(INC) -o $(EXE) --ptxas-options=-v

clean:
	rm -f $(EXE)
