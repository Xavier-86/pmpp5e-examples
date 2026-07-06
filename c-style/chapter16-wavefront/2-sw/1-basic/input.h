void generateQuery(T* reference, T* query, unsigned int N) {
    const float PROB_MATCH = 0.80f;
    const float PROB_INS   = 0.10f;
    const float PROB_DEL   = 1.00f - PROB_MATCH - PROB_INS;
    assert(PROB_MATCH >= 0.00f && PROB_MATCH <= 1.00f);
    assert(PROB_INS   >= 0.00f && PROB_INS   <= 1.00f);
    assert(PROB_DEL   >= 0.00f && PROB_DEL   <= 1.00f);
    unsigned int r = 0, q = 0;
    while(r < N && q < N) {
        float prob = rand()*1.0f/RAND_MAX;
        if(prob < PROB_MATCH) {
            query[q++] = reference[r++]; // Match
        } else if(prob < PROB_MATCH + PROB_INS) {
            query[q++] = rand()%256; // Insertion
        } else {
            ++r; // Deletion
        }
    }
    while(q < N) {
        query[q++] = rand()%256; // Tail insertions
    }
}

static void read_input(T* rea, T* ref, unsigned int length) {
    printf("length\t%u\n", length);
#if 1
    srand(time(NULL));
    for (unsigned int i = 0; i < length; i++) {
        int bp = ((int)rand())%4;
        if(bp == 0) rea[i] = 'A';
        else if(bp == 1) rea[i] = 'C';
        else if(bp == 2) rea[i] = 'G';
        else rea[i] = 'T';
        bp = ((int)rand())%4;
        if(bp == 0) ref[i] = 'A';
        else if(bp == 1) ref[i] = 'C';
        else if(bp == 2) ref[i] = 'G';
        else ref[i] = 'T';
    }
#else
	rea[0] = 'G';
	rea[1] = 'G';
	rea[2] = 'T';
	rea[3] = 'T';
	ref[0] = 'T';
	ref[1] = 'G';
	ref[2] = 'T';
	ref[3] = 'T';
#endif
}

void print_matrix(int* matrix, int A, int B){
	// Print
 	for(int x=0; x < A; x++){
	    for(int y=0; y < B; y++){
            printf("%d\t", matrix[x * B + y]);
   		}
		printf("\n");
    }
  	printf("\n");
}
