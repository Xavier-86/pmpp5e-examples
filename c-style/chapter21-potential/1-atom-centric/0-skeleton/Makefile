
NVCC    	= nvcc
NVCC_FLAGS  = -arch=sm_70
OBJ     	= main.o kernel.o
EXE     	= potential


default: $(EXE)

%.o: %.cu
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

$(EXE): $(OBJ)
	$(NVCC) $(NVCC_FLAGS) $(OBJ) -o $(EXE)

clean:
	rm -rf $(OBJ) $(EXE)

