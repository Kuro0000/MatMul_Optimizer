// Test di pow_cpu_tab (versione scalare) contro pow() in double.
//
// Va messo nella stessa cartella di minkowski.c, che viene incluso cosi' com'e':
// il suo main viene rinominato, quindi il test prova sempre il codice aggiornato.
//
//   gcc -O2 -mavx2 -mfma -o test_pow test_pow_scalare.c -lm && ./test_pow
//
// Per ogni categoria stampa: casi provati, errore massimo, casi gravi
// (NaN, risultato negativo, Inf dove non ci va, errore oltre il 50%)
// e, se qualcosa non va, il caso peggiore.

#define main main_minkowski
#include "minkowski.c"
#undef main

typedef struct {
    const char *nome;
    float p;
    long casi, gravi;
    double emax;          // errore massimo
    float d_max, y_max;   // caso peggiore: ingresso e risultato
    double ref_max;       //                e valore atteso
} Stat;

static float bits2f(uint32_t u) { float f; memcpy(&f, &u, sizeof f); return f; }

// Errore del risultato y rispetto al valore atteso ref.
// Per i risultati normali e' l'errore relativo. Sotto 2^-126 (zona dei subnormali)
// lo misuro rispetto a 2^-126, perche' li' anche il valore esatto ha pochi bit.
static double errore(float y, double ref) {
    if (ref >= 0x1p128) return (y == INFINITY) ? 0.0 : INFINITY;   // overflow: atteso +Inf
    if (isnan(y) || isinf(y) || y < 0.0f) return INFINITY;
    return fabs((double)y - ref) / fmax(ref, 0x1p-126);
}

static void prova(Stat *s, float d, float p) {
    float y = pow_cpu_tab(d, p);
    double ref = pow(fabs((double)d), (double)p);
    double e = errore(y, ref);
    s->casi++;
    if (e > 0.5) s->gravi++;
    if (s->casi == 1 || e > s->emax) {
        s->emax = e; s->d_max = d; s->y_max = y; s->ref_max = ref;
    }
}

// Errore accettato: l'approssimazione con le tabelle sbaglia di qualche millesimo,
// e l'errore sul log2 viene moltiplicato per p.
static double tolleranza(float p) { return 2e-3 + 1.5e-3 * p; }

static void stampa(const Stat *s) {
    int ok = (s->gravi == 0) && (s->emax <= tolleranza(s->p));
    printf("%-26s %5g %9ld   %-10.2e %7ld   %s", s->nome, s->p, s->casi, s->emax, s->gravi,
           ok ? "OK" : "NO");
    if (!ok) printf("   peggiore: d = %g -> %g (atteso %g)", s->d_max, s->y_max, s->ref_max);
    printf("\n");
}

int main(void) {
    init_tabelle();
    const float ps[] = {0.05f, 0.1f, 0.5f, 1.0f, 2.0f, 3.0f};
    const int np = sizeof ps / sizeof ps[0];

    printf("%-26s %5s %9s   %-10s %7s   %s\n", "categoria", "p", "casi", "err. max", "gravi", "esito");

    // 1. Zero, +0 e -0: deve venire 0
    for (int j = 0; j < np; j++) {
        Stat s = {"zero", ps[j]};
        prova(&s, 0.0f, ps[j]);
        prova(&s, -0.0f, ps[j]);
        stampa(&s);
    }

    // 2. Tutti i subnormali in ingresso (2^23 - 1 valori)
    for (int j = 0; j < np; j++) {
        Stat s = {"subnormali in ingresso", ps[j]};
        for (uint32_t b = 1; b < 0x00800000u; b++) prova(&s, bits2f(b), ps[j]);
        stampa(&s);
    }

    // 3. Normali in ingresso, da 2^-126 a 2^(127/p) in scala logaritmica
    //    (il limite alto tiene il risultato sotto 2^127, l'overflow ha la sua categoria)
    for (int j = 0; j < np; j++) {
        Stat s = {"normali in ingresso", ps[j]};
        double hi = fmin(127.0, 127.0 / ps[j]);
        for (int i = 0; i < 4000000; i++) {
            double e = -126.0 + (hi + 126.0) * i / 4000000.0;
            prova(&s, (float)exp2(e), ps[j]);
        }
        stampa(&s);
    }

    // 4. Risultati sotto 2^-126: x = p*log2(d) da -200 a -120
    //    (zona dei subnormali in uscita e, sotto -150, risultato 0)
    const float pg[] = {1.5f, 2.0f, 3.0f};
    for (int j = 0; j < 3; j++) {
        Stat s = {"risultati sotto 2^-126", pg[j]};
        for (int i = 0; i <= 80000; i++) {
            double x = -200.0 + 80.0 * i / 80000.0;
            prova(&s, (float)exp2(x / pg[j]), pg[j]);
        }
        stampa(&s);
    }

    // 5. Overflow: x = p*log2(d) da 129 a 250, atteso +Inf
    //    (p = 10 e 20 sono le radici finali con p = 0.1 e 0.05)
    const float po[] = {2.0f, 3.0f, 10.0f, 20.0f};
    for (int j = 0; j < 4; j++) {
        Stat s = {"overflow (atteso +Inf)", po[j]};
        for (int i = 0; i <= 12100; i++) {
            double x = 129.0 + 121.0 * i / 12100.0;
            prova(&s, (float)exp2(x / po[j]), po[j]);
        }
        stampa(&s);
    }

    // 6. Segno: pow(-d) deve dare esattamente gli stessi bit di pow(d)
    long diversi = 0, n = 0;
    for (uint32_t b = 1; b < 0x7F800000u; b += 997, n++) {
        float d = bits2f(b), a = pow_cpu_tab(d, 0.5f), c = pow_cpu_tab(-d, 0.5f);
        if (memcmp(&a, &c, sizeof a) != 0) diversi++;
    }
    printf("%-26s %5g %9ld   %-10s %7ld   %s\n", "segno: pow(-d) = pow(d)", 0.5, n, "-", diversi,
           diversi ? "NO" : "OK");
    return 0;
}
