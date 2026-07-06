#ifndef _PARAMS_H_
#define _PARAMS_H_

typedef struct Params {
    unsigned int device;
    unsigned int length;
    unsigned int n_gpu_threads;
}Params;

static void usage() {
    fprintf(stderr,
        "\nUsage:  ./sw [options]"
        "\n"
        "\nGeneral options:"
        "\n    -h        help"
        "\n    -d <D>    device (default=0)"
        "\n    -i <I>    # of device threads per block (default=64)"
        "\n"
        "\nBenchmark-specific options:"
        "\n    -l <L>    length (default=10000 elements)"
        "\n");
}

struct Params input_params(int argc, char **argv) {
    struct Params p;
    p.device    = 0;
    p.length    = 10000;
    p.n_gpu_threads = 64;

    int opt;
    while((opt = getopt(argc, argv, "hd:l:i:")) >= 0) {
        switch(opt) {
        case 'h':
        usage();
        exit(0);
        break;
        case 'd': p.device        = atoi(optarg); break;
        case 'l': p.length        = atoi(optarg); break;
        case 'i': p.n_gpu_threads = atoi(optarg); break;
        default:
            fprintf(stderr, "\nUnrecognized option!\n");
            usage();
            exit(0);
        }
    }
    return p;
}

#endif
