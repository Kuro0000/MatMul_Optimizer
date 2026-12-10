// Matrice delle distanze di Minkowski su CPU, con e senza il trucco dei bit IEEE 754
//
//     C[i][j] = somma_k |A[i][k] - B[j][k]|^p        A: N query x D feature, B: M punti x D feature
//
// E' la distanza L_p elevata alla p, usata per k-NN e clustering con p frazionario (per il k-NN
// la radice 1/p finale non serve, perche' non cambia l'ordine dei vicini).
// La struttura e' quella della moltiplicazione tra matrici C = A * B^T, in cui il prodotto
// diventa |a - b|^p.
//
// Uso:           ./minkowski [N] [M] [D] [p] [reps]     default: 1024 1024 256 0.5 3
//                N, M, D multipli di 32

#include <emmintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <immintrin.h>
#include <x86intrin.h>
#include <time.h>



#define SSE_DATA_LANE 8


#define K 7                         // bit delle tabelle di correzione: 2^K = 128 voci
#define NT (1 << K)
#define BIAS_32 ((int32_t)127 << 23)
#define LP_MIN (-126 * (1 << 23))   // p * log2|d| limitato a -126: sotto, |d|^p e' ~0
#define REPS_MAX 32

// log2(1.5+f) ~ L0 + f(L1 + f(L2 + f L3)),  f in [-0.5,0.5]   (err. max assoluto 6.4e-4)
#define L0  0.585576082f
#define L1  0.960437824f
#define L2 -0.339755860f
#define L3  0.158248703f
// 2^f ~ E0 + f(E1 + f(E2 + f E3)),           f in [-0.5,0.5]   (err. max relativo 7.5e-5)
#define E0  0.999928074f
#define E1  0.693260985f
#define E2  0.242611122f
#define E3  0.0551716691f
#define MAGIC 12582912.0f                      // 1.5 * 2^23

double cpuSecond() {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ((double)ts.tv_sec + (double)ts.tv_nsec * 1.e-9);
}

// ---------------------------------------------------------------------------
// Tabelle di correzione (centro della cella, come nei vostri file), con il BIAS gia' incluso:
//   log2:  L = bit(|d|) + tab_log[r] = (bit(|d|) - BIAS) + Elog[r]     -> log2|d| * 2^23
//   exp2:  bit(risultato) = Lp + tab_exp[r] = Lp + BIAS + Eexp[r]
// ---------------------------------------------------------------------------
static int32_t h_log[NT], h_exp[NT];

static void init_tabelle(void) {
    for (int i = 0; i < NT; i++) {
        double x = (i + 0.5) / NT;
        h_log[i] = (int32_t)lround((log2(1 + x) - x) * (1 << 23)) - BIAS_32;
        h_exp[i] = (int32_t)lround((exp2(x) - 1 - x) * (1 << 23)) + BIAS_32;
    }
}

// Cella della tabella: i K bit piu' alti della mantissa (o della parte frazionaria del log)
#define RIGA(x) (((x) >> (23 - K)) & (NT - 1))

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------
static void minkowski_cpu(const float *A, const float *B, float *C, int N, int M, int D, float p) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < M; j++) {
            float acc = 0.0f;
            for (int k = 0; k < D; k++)
                acc += powf(fabsf(A[i * D + k] - B[j * D + k]), p);
            C[i * M + j] = powf(acc, 1/p);
        }
}


// ---------------------------------------------------------------------------
// CPU con tabelle
// ---------------------------------------------------------------------------
static inline float pow_cpu_tab(float d, float p) {
    int32_t b;
    memcpy(&b, &d, sizeof b);
    b &= 0x7FFFFFFF;      // bit di |d|
    if (b < 0x00800000) {
        if (b == 0)
            return 0.0f;
        float temp = (float)b;
        memcpy(&b, &temp, sizeof b);
        b -= 149 << 23;
    }
    int32_t L = b + h_log[RIGA(b)];
    int32_t Lp = (int32_t)((float)L * p);
    int32_t scale_bits = BIAS_32;               // 1.0f in bit IEEE 754 (E = 127)
    if (Lp < LP_MIN) {
        Lp += 64 << 23;
        scale_bits -= 64 << 23;
    }

    int32_t r = Lp + h_exp[RIGA(Lp)];
    float y, scale;
    memcpy(&y, &r, sizeof y);
    memcpy(&scale, &scale_bits, sizeof scale);
    return y * scale;
}


static void minkowski_cpu_tabelle(const float *A, const float *B, float *C, int N, int M, int D, float p) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < M; j++) {
            float acc = 0.0f;
            for (int k = 0; k < D; k++)
                acc += pow_cpu_tab(A[i * D + k] - B[j * D + k], p);
            C[i * M + j] = pow_cpu_tab(acc, 1.0f/p);
        }
}


// ---------------------------------------------------------------------------
// CPU polinomiale
// ---------------------------------------------------------------------------

/*static inline float log2_poly(float d) {
    uint32_t b;
    d = fabsf(d);
    memcpy(&b, &d, sizeof b);
    int32_t  e  = (int32_t)(b >> 23) - 127;                  // parte intera
    uint32_t mb = (b & 0x007FFFFFu) | 0x3F800000u;           // 1+M in [1,2)
    float m;
    memcpy(&m, &mb, sizeof m);
    float f = m - 1.5f;
    float q = fmaf(fmaf(fmaf(L3, f, L2), f, L1), f, L0);     // 3 FMA
    return (float)e + q;
}

static inline float exp2_poly(float x) {
    if (x < -125.0f) x = -125.0f;                            // evita esponente <= 0
    if (x >  126.0f) x =  126.0f;
    float t = x + MAGIC;                                     // arrotonda x a n
    float f = x - (t - MAGIC);                               // f in [-0.5,0.5]
    float q = fmaf(fmaf(fmaf(E3, f, E2), f, E1), f, E0);     // 3 FMA
    uint32_t tb, qb;
    memcpy(&tb, &t, sizeof tb);
    memcpy(&qb, &q, sizeof qb);
    qb += tb << 23;                                          // somma n all'esponente
    memcpy(&q, &qb, sizeof q);
    return q;
}*/

static inline float pow_cpu_pol(float d, float p) {
    uint32_t b;
    memcpy(&b, &d, sizeof b);
    b &= 0x7FFFFFFFu;
    if (b < 0x00800000) {
        if (b == 0)
            return 0.0f;
        float temp = (float)b;
        memcpy(&b, &temp, sizeof b);
        b -= 149 << 23;
    }
    int32_t  e  = (int32_t)(b >> 23) - 127;                  // parte intera
    uint32_t mb = (b & 0x007FFFFFu) | 0x3F800000u;           // 1+M in [1,2)
    //0x3F800000u fissa l'esponente a 127, al calcolo del bias 127-127=0
    float m;
    memcpy(&m, &mb, sizeof m);
    float f = m - 1.5f; //valore tra -0.5 e 0-5 per i coefficienti
    float q = fmaf(fmaf(fmaf(L3, f, L2), f, L1), f, L0);     // 3 FMA ??

    float x = ((float)e + q) * p; // ((E − 127)+log2⁡(1+M)) * p

    float scale = 1.0f;
    if (x < -125.0f) {
        x += 64.0f;
        // 0x1F800000u è il float 2^-64 (esponente: 127 - 64 = 63)
        uint32_t sc_bits = 0x1F800000u;
        memcpy(&scale, &sc_bits, sizeof scale);
    }
    if (x >  126.0f) x =  126.0f;

    float t = x + MAGIC;  // arrotonda x a n facendo 1.5<<23, prima per trovare i coefficienti sottraevamo, ora lo sommiamo scalandolo
    f = x - (t - MAGIC); // f in [-0.5,0.5], troviamo il margine creato con la somma di 1.5<<23

    q = fmaf(fmaf(fmaf(E3, f, E2), f, E1), f, E0);     // 3 FMA ??
    uint32_t tb, qb;
    memcpy(&tb, &t, sizeof tb);
    memcpy(&qb, &q, sizeof qb);
    qb += tb << 23;                                          // somma n all'esponente
    memcpy(&q, &qb, sizeof q);

    return q *scale;
}
static inline __m256 pow_SIMD_poly (__m256 val, float p){
    __m256 p_reg =_mm256_set1_ps(p);
    __m256 magic_reg = _mm256_set1_ps(MAGIC);
    __m256i val_i = _mm256_castps_si256(val);
    __m256 costante = _mm256_set1_ps(1.5f);
    __m256 limite_inferiore = _mm256_set1_ps(-125.0f);
    __m256 limite_superiore = _mm256_set1_ps(126.0f);
    __m256i mask = _mm256_set1_epi32(0x7FFFFFFF);
    __m256i mask_mantissa =_mm256_set1_epi32( 0x007FFFFF);
    __m256i mask_esponente_127 = _mm256_set1_epi32(0x3F800000);
    __m256i bias = _mm256_set1_epi32(127);
    __m256 l0 = _mm256_set1_ps(L0);
    __m256 l1 = _mm256_set1_ps(L1);
    __m256 l2 = _mm256_set1_ps(L2);
    __m256 l3 = _mm256_set1_ps(L3);
    __m256 e0 = _mm256_set1_ps(E0);
    __m256 e1 = _mm256_set1_ps(E1);
    __m256 e2 = _mm256_set1_ps(E2);
    __m256 e3 = _mm256_set1_ps(E3);

    val_i = _mm256_and_si256(val_i, mask);
    __m256i e = _mm256_srli_epi32(val_i, 23);
    e =  _mm256_sub_epi32(e, bias);
    __m256i mb = _mm256_and_si256(val_i, mask_mantissa);
    mb = _mm256_or_si256(mb,  mask_esponente_127);
    __m256 f = _mm256_castsi256_ps(mb);
    f = _mm256_sub_ps(f, costante);
    __m256 q = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(l3, f, l2), f,  l1), f, l0);

    __m256 x = _mm256_add_ps(_mm256_cvtepi32_ps(e), q);
    x = _mm256_mul_ps(x, p_reg);

    x = _mm256_max_ps(x, limite_inferiore);
    x = _mm256_min_ps(x, limite_superiore);

    __m256 t = _mm256_add_ps(x, magic_reg);
    f = _mm256_sub_ps(x, _mm256_sub_ps(t,magic_reg));
     q = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(e3, f, e2), f,  e1), f, e0);
     __m256i tb, qb;
      tb = _mm256_castps_si256(t);
      tb = _mm256_slli_epi32(tb, 23);
       qb =_mm256_castps_si256(q);
    qb = _mm256_add_epi32(qb, tb);

    return _mm256_castsi256_ps(qb);
}

static void minkowski_cpu_polinomiale(const float *A, const float *B, float *C, int N, int M, int D, float p) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < M; j++) {
            float acc = 0.0f;
            for (int k = 0; k < D; k++)
                acc += pow_cpu_pol(A[i * D + k] - B[j * D + k], p);
            C[i * M + j] = pow_cpu_pol(acc, 1.0f/p);
        }
}


// ---------------------------------------------------------------------------
// SIMD
// ---------------------------------------------------------------------------
//


static inline __m256 pow_SIMD(__m256 val, float p){
    __m256 p_reg =_mm256_set1_ps(p);
    __m256i val_i = _mm256_castps_si256(val);
    __m256i mask = _mm256_set1_epi32(0x7FFFFFFF);
    __m256i mriga = _mm256_set1_epi32(NT - 1);
    __m256i bias = _mm256_set1_epi32(BIAS_32);
    __m256i lp_min = _mm256_set1_epi32(LP_MIN);

    val_i = _mm256_and_si256(val_i, mask);
    val_i = _mm256_sub_epi32(val_i, bias);
    val = _mm256_cvtepi32_ps(val_i);
    val = _mm256_mul_ps(val, p_reg);
    val_i = _mm256_cvtps_epi32(val);
    val_i = _mm256_max_epi32(val_i, lp_min);
    val_i = _mm256_add_epi32(val_i, bias);
    return _mm256_castsi256_ps(val_i);
}




static inline void minkowski_SIMD(const float *A, const float *B, float *C, int N, int M, int D, float p) {
    __m256 tempA;
    __m256 tempB;
    __m256 tempD;
    __m256 accV;
    __m128 vlow, vhigh, shuf, sums;
    float acc;

    for (int i = 0; i < N; i++){
        for (int j = 0; j < M; j++) {
            accV = _mm256_setzero_ps();
            for (int k = 0;k<D; k += SSE_DATA_LANE){
                tempA =_mm256_loadu_ps(A + D * i  + k);
                tempB = _mm256_loadu_ps(B + j * D +k);
                tempD = _mm256_sub_ps(tempA, tempB);
                tempD = pow_SIMD(tempD, p);
                accV = _mm256_add_ps(accV, tempD);
            }

            // 1. Estrae i 128 bit alti (4 float) e li somma ai 128 bit bassi (4 float)
            vlow  = _mm256_castps256_ps128(accV);
            vhigh = _mm256_extractf128_ps(accV, 1); // 1 indica la metà superiore
            vlow = _mm_add_ps(vlow, vhigh);             // Ora abbiamo 4 somme parziali

            // 2. Riduce da 4 float a 2 float
            // _mm_movehl_ps sposta i 2 float alti nei 2 bassi
            shuf = _mm_movehl_ps(vlow, vlow);
            sums = _mm_add_ps(vlow, shuf);       // Ora abbiamo 2 somme parziali

            // 3. Riduce da 2 float a 1 float
            // Sposta il secondo elemento nella prima posizione e somma
            shuf = _mm_shuffle_ps(sums, sums, _MM_SHUFFLE(1, 1, 1, 1));
            sums = _mm_add_ss(sums, shuf);              // Somma solo il primo elemento (scalare)

            // 4. Estrae il float finale dal registro XMM
            acc = _mm_cvtss_f32(sums);


            //C[i * M + j] = powf(acc, 1/p);
            C[i * M + j] = pow_cpu_tab(acc, 1.0f/p);
        }
    }}


static inline __m256 pow_SIMD_tab(__m256 val, float p){
    __m256 p_reg =_mm256_set1_ps(p);
    __m256i val_i = _mm256_castps_si256(val);
    __m256i mask = _mm256_set1_epi32(0x7FFFFFFF);
    __m256i mriga = _mm256_set1_epi32(NT - 1);
    __m256i idx;
    //__m256i bias = _mm256_set1_epi32(BIAS_32);
    __m256i lp_min = _mm256_set1_epi32(LP_MIN);

    val_i = _mm256_and_si256(val_i, mask);
    //val_i = _mm256_sub_epi32(val_i, bias);
    idx = _mm256_and_si256(_mm256_srli_epi32(val_i, 23 - K), mriga);
    val_i = _mm256_add_epi32(val_i, _mm256_i32gather_epi32(h_log, idx, 4));
    val = _mm256_cvtepi32_ps(val_i);
    val = _mm256_mul_ps(val, p_reg);
    val_i = _mm256_cvtps_epi32(val);
    val_i = _mm256_max_epi32(val_i, lp_min);
    //val_i = _mm256_add_epi32(val_i, bias);
    idx = _mm256_and_si256(_mm256_srli_epi32(val_i, 23 - K), mriga);
    val_i = _mm256_add_epi32(val_i, _mm256_i32gather_epi32(h_exp, idx, 4));
    return _mm256_castsi256_ps(val_i);
}




static inline void minkowski_SIMD_tab(const float *A, const float *B, float *C, int N, int M, int D, float p) {
    __m256 tempA;
    __m256 tempB;
    __m256 tempD;
    __m256 accV;
    __m128 vlow, vhigh, shuf, sums;
    float acc;

    for (int i = 0; i < N; i++){
        for (int j = 0; j < M; j++) {
            accV = _mm256_setzero_ps();
            for (int k = 0;k<D; k += SSE_DATA_LANE){
                tempA =_mm256_loadu_ps(A + D * i  + k);
                tempB = _mm256_loadu_ps(B + j * D +k);
                tempD = _mm256_sub_ps(tempA, tempB);
                tempD = pow_SIMD_tab(tempD, p);
                accV = _mm256_add_ps(accV, tempD);
            }

            // 1. Estrae i 128 bit alti (4 float) e li somma ai 128 bit bassi (4 float)
            vlow  = _mm256_castps256_ps128(accV);
            vhigh = _mm256_extractf128_ps(accV, 1); // 1 indica la metà superiore
            vlow = _mm_add_ps(vlow, vhigh);             // Ora abbiamo 4 somme parziali

            // 2. Riduce da 4 float a 2 float
            // _mm_movehl_ps sposta i 2 float alti nei 2 bassi
            shuf = _mm_movehl_ps(vlow, vlow);
            sums = _mm_add_ps(vlow, shuf);       // Ora abbiamo 2 somme parziali

            // 3. Riduce da 2 float a 1 float
            // Sposta il secondo elemento nella prima posizione e somma
            shuf = _mm_shuffle_ps(sums, sums, _MM_SHUFFLE(1, 1, 1, 1));
            sums = _mm_add_ss(sums, shuf);              // Somma solo il primo elemento (scalare)

            // 4. Estrae il float finale dal registro XMM
            acc = _mm_cvtss_f32(sums);


            //C[i * M + j] = powf(acc, 1/p);
            C[i * M + j] = pow_cpu_tab(acc, 1.0f/p);
        }
    }}

static inline void minkowski_SIMD_poly(const float *A, const float *B, float *C, int N, int M, int D, float p){
    __m256 tempA;
    __m256 tempB;
    __m256 tempD;
    __m256 accV;
    __m128 vlow, vhigh, shuf, sums;
    float acc;

    for (int i = 0; i < N; i++){
        for (int j = 0; j < M; j++) {
            accV = _mm256_setzero_ps();
            for (int k = 0;k<D; k += SSE_DATA_LANE){
                tempA =_mm256_loadu_ps(A + D * i  + k);
                tempB = _mm256_loadu_ps(B + j * D +k);
                tempD = _mm256_sub_ps(tempA, tempB);
                tempD = pow_SIMD_poly(tempD, p);
                accV = _mm256_add_ps(accV, tempD);
            }

            // 1. Estrae i 128 bit alti (4 float) e li somma ai 128 bit bassi (4 float)
             vlow  = _mm256_castps256_ps128(accV);
             vhigh = _mm256_extractf128_ps(accV, 1); // 1 indica la metà superiore
            vlow = _mm_add_ps(vlow, vhigh);             // Ora abbiamo 4 somme parziali

            // 2. Riduce da 4 float a 2 float
            // _mm_movehl_ps sposta i 2 float alti nei 2 bassi
             shuf = _mm_movehl_ps(vlow, vlow);
             sums = _mm_add_ps(vlow, shuf);       // Ora abbiamo 2 somme parziali

            // 3. Riduce da 2 float a 1 float
            // Sposta il secondo elemento nella prima posizione e somma
            shuf = _mm_shuffle_ps(sums, sums, _MM_SHUFFLE(1, 1, 1, 1));
            sums = _mm_add_ss(sums, shuf);              // Somma solo il primo elemento (scalare)

            // 4. Estrae il float finale dal registro XMM
            acc = _mm_cvtss_f32(sums);


            //C[i * M + j] = powf(acc, 1/p);
            C[i * M + j] = pow_cpu_pol(acc, 1/p);
        }
    }
}
// ---------------------------------------------------------------------------
// Misura e accuratezza
// ---------------------------------------------------------------------------
/*static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}*/

// Errore relativo massimo rispetto al riferimento e percentuale di query con lo stesso vicino
static void accuratezza(const float *C, const float *ref, int N, int M, double *emax) {
    double e = 0;
    for (size_t x = 0; x < (size_t)N * M; x++) {
        if (isnan(C[x]) || isinf(C[x])) { *emax = INFINITY; return; }
        double diff = fabs((double)C[x] - ref[x]);
        double r = (ref[x] != 0.0f) ? diff / ref[x] : diff;   // punti identici: distanza 0
        if (r > e) e = r;
    }
    *emax = e;
}

int main(int argc, char **argv) {

    int N = (argc > 1) ? atoi(argv[1]) : 1024;
    int M = (argc > 2) ? atoi(argv[2]) : 1024;
    int D = (argc > 3) ? atoi(argv[3]) : 256;
    float p = (argc > 4) ? (float)atof(argv[4]) : 0.5f;
    int reps = (argc > 5) ? atoi(argv[5]) : 1;
    double termini = (double)N * M * D;

    if (N <= 0 || M <= 0 || D <= 0) {
        printf("N, M e D devono essere positivi.\n");
        return 1;
    }
    if (D % SSE_DATA_LANE != 0) {
        printf("D deve essere multiplo di %d.\n", SSE_DATA_LANE);
        return 1;
    }
    if ((double)N * M > INT_MAX || (double)N * D > INT_MAX || (double)M * D > INT_MAX) {
        printf("Matrici troppo grandi per indici a 32 bit.\n");
        return 1;
    }
    if (reps < 1 || reps > REPS_MAX) reps = 3;

    init_tabelle();


    size_t nA = (size_t)N * D, nB = (size_t)M * D, nC = (size_t)N * M;
    float *A = (float *)malloc(nA * sizeof(float));
    float *B = (float *)malloc(nB * sizeof(float));
    float *C_cpu = (float *)malloc(nC * sizeof(float));
    float *C_trc_tab = (float *)malloc(nC * sizeof(float));
    float *C_trc_pol = (float *)malloc(nC * sizeof(float));
    float *C_simd = (float *)malloc(nC * sizeof(float));
    float *C_simd_poly = (float *)malloc(nC * sizeof(float));

    if (!A || !B || !C_cpu || !C_trc_tab || !C_trc_pol || !C_simd ) {
        printf("Memoria host insufficiente.\n");
        return 1;
    }

    double t0, t_cpu, t_cpu_tab, t_cpu_pol, t_simd, t_simd_poly;
    double avg_t_cpu = 0, avg_t_cpu_tab = 0, avg_t_cpu_pol = 0, avg_t_simd = 0, avg_t_simd_poly = 0;
    double e_cpu_tab = 0, e_cpu_pol = 0, e_simd = 0, e_simd_poly = 0;
    double avg_e_cpu_tab = 0, avg_e_cpu_pol = 0, avg_e_simd = 0, avg_e_simd_poly = 0;

    srand(42);

    printf("%-26s %11s %11s %14s\n", "versione", "tempo [s]", "Gtermini/s", "err. rel. max");
    printf("-----------------------------------------------------------------\n");

    for (int i = 0; i < reps; i++) {
        for (size_t x = 0; x < nA; x++) A[x] = (float)rand() / ((float)RAND_MAX + 1.0f);   // feature in [0, 1]
        for (size_t x = 0; x < nB; x++) B[x] = (float)rand() / ((float)RAND_MAX + 1.0f);

        // ---------------- CPU ----------------
        t0 = cpuSecond();
        minkowski_cpu(A, B, C_cpu, N, M, D, p);
        t_cpu = cpuSecond() - t0;

        t0 = cpuSecond();
        minkowski_cpu_tabelle(A, B, C_trc_tab, N, M, D, p);
        t_cpu_tab = cpuSecond() - t0;

        t0 = cpuSecond();
        minkowski_cpu_polinomiale(A, B, C_trc_pol, N, M, D, p);
        t_cpu_pol = cpuSecond() - t0;


        // ---------------- SIMD ----------------
        t0 = cpuSecond();
        minkowski_SIMD(A, B, C_simd, N, M, D, p);
        t_simd = cpuSecond() - t0;

        t0 = cpuSecond();
        minkowski_SIMD_poly(A, B, C_simd_poly, N, M, D, p);
        t_simd_poly = cpuSecond() - t0;

        // ---------------- Risultati ----------------

        accuratezza(C_trc_tab, C_cpu, N, M, &e_cpu_tab);
        accuratezza(C_trc_pol, C_cpu, N, M, &e_cpu_pol);
        accuratezza(C_simd, C_cpu, N, M, &e_simd);
        accuratezza(C_simd_poly, C_cpu, N, M, &e_simd_poly);
        avg_t_cpu += t_cpu;
        avg_t_cpu_tab += t_cpu_tab;
        avg_t_cpu_pol += t_cpu_pol;
        avg_t_simd += t_simd;
        avg_t_simd_poly += t_simd_poly;

        avg_e_cpu_tab += e_cpu_tab;
        avg_e_cpu_pol += e_cpu_pol;
        avg_e_simd += e_simd;
        avg_e_simd_poly += e_simd_poly;
        printf("%-26s %11.3f %11.3f %14.2e\n", "CPU standard", t_cpu, termini / t_cpu / 1e9, 0.0);
        printf("%-26s %11.3f %11.3f %14.2e\n", "CPU tabelle", t_cpu_tab, termini / t_cpu_tab / 1e9, e_cpu_tab);
        printf("%-26s %11.3f %11.3f %14.2e\n", "CPU polinomiale", t_cpu_pol, termini / t_cpu_pol / 1e9, e_cpu_pol);
        printf("%-26s %11.3f %11.3f %14.2e\n", "SIMD tabella", t_simd, termini / t_simd / 1e9, e_simd);
        printf("%-26s %11.3f %11.3f %14.2e\n", "SIMD polinomiale", t_simd_poly, termini / t_simd_poly / 1e9, e_simd_poly);
    }

    avg_t_cpu /= reps;
    avg_t_cpu_tab /= reps;
    avg_t_cpu_pol /= reps;
    avg_t_simd /= reps;
    avg_t_simd_poly /= reps;

    avg_e_cpu_tab /= reps;
    avg_e_cpu_pol /= reps;
    avg_e_simd /= reps;
    avg_e_simd_poly /= reps;

    printf("\n");
    printf("Tempo medio:\n");
    printf("CPU standard:   %.2f s\n", avg_t_cpu);
    printf("CPU con tabelle:   %.2f s\n", avg_t_cpu_tab);
    printf("CPU polinomiale:   %.2f s\n", avg_t_cpu_pol);
    printf("SIMD tabella:   %.2f s\n", avg_t_simd);
    printf("SIMD polinomiale:   %.2f s\n", avg_t_simd_poly);
    printf("\n");
    printf("Speedup rispetto a powf:\n");
    printf("CPU con tabelle:   %.2fx rispetto a powf\n", avg_t_cpu / avg_t_cpu_tab);
    printf("CPU polinomiale:   %.2fx rispetto a powf\n", avg_t_cpu / avg_t_cpu_pol);
    printf("SIMD tabella:   %.2fx rispetto a powf\n", avg_t_cpu / avg_t_simd);
    printf("SIMD polinomiale:   %.2fx rispetto a powf\n", avg_t_cpu / avg_t_simd_poly);

    printf("\n");
    printf("Errore relativo medio:\n");
    printf("CPU con tabelle:   %.2e\n", avg_e_cpu_tab);
    printf("CPU polinomiale:   %.2e\n", avg_e_cpu_pol);
    printf("SIMD tabella:   %.2e\n", avg_e_simd);
    printf("SIMD polinomiale:   %.2e\n", avg_e_simd_poly);
    free(A); free(B); free(C_cpu); free(C_trc_tab); free(C_trc_pol); free(C_simd); free(C_simd_poly);
    return 0;
}
