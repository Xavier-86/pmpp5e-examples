
#define TILE_WIDTH 16

#define _X(n, c, h, w) X[(n)*(C*H_in*W_in) + (c)*(H_in*W_in) + (h)*W_in + (w)]
#define _W(m, c, p, q) W[(m)*(C*K*K) + (c)*(K*K) + (p)*K + (q)]
#define _Y(n, m, h, w) Y[(n)*(M*H_out*W_out) + (m)*(H_out*W_out) + (h)*W_out + (w)]

#define divceil(n, m) (((n)-1) / (m) + 1)

void convlayerforward_mm_gpu(int N, int M, int C, int H_in, int W_in, int K, float* X, float* W, float* Y);
