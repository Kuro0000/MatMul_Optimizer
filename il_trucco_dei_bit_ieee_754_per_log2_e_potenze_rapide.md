# Il trucco dei bit IEEE 754: calcolo rapido di $`\log_2\vert{}d\vert{}`$ e $`\vert{}d\vert{}^p`$

Questo documento spiega come sia possibile calcolare il logaritmo in base 2 e l'elevamento a potenza di un numero in virgola mobile (`float` a 32 bit) utilizzando esclusivamente operazioni aritmetiche su numeri interi e piccole tabelle di lookup, evitando le costose istruzioni trascendenti (`log2f`, `exp2f`, `powf`).

## 1. Come è fatto un `float` in memoria (IEEE 754)

Nello standard **IEEE 754 a singola precisione (32 bit)**, un numero `float` è memorizzato su 4 byte suddivisi in tre campi:

| Bit 31 (1 bit) | Bit 30 – 23 (8 bit) | Bit 22 – 0 (23 bit) | 
| ----- | ----- | ----- | 
| **Segno ($`S`$)** | **Esponente con bias ($`E`$)** | **Mantissa frazionaria ($`m`$)** | 

* **Segno ($`S`$):** vale `0` per i numeri positivi, `1` per i negativi.

* **Esponente ($`E`$):** è un intero senza segno compreso tra $`0`$ e $`255`$, spostato (*biased*) di $`127`$. L'esponente reale del numero è $`E - 127`$.

* **Mantissa ($`m`$):** sono i 23 bit dopo la virgola di un numero binario normalizzato del tipo $`1.\text{xxxxxxx}_2`$. Il suo valore reale frazionario è:

  $`\displaystyle M = \frac{m}{2^{23}} \in [0, 1)`$

Per qualsiasi numero normalizzato ($`1 \le E \le 254`$), il valore reale rappresentato è:

```math
\vert{}d\vert{} = (1 + M) \cdot 2^{E - 127}
```

## 2. Leggere i bit di un `float` come un intero

Cosa succede se prendiamo gli stessi 32 bit in memoria di un numero positivo $`\vert{}d\vert{}`$ (con bit di segno $`S = 0`$) e li interpretiamo come un normale numero intero a 32 bit $`I_d`$?

* Il campo $`E`$ inizia al bit 23: in binario posizionale, il bit 23 ha peso $`2^{23}`$. Quindi il campo $`E`$ contribuisce al valore intero per $`E \cdot 2^{23}`$.

* Il campo $`m`$ occupa i 23 bit più bassi (peso $`2^0 = 1`$), e sappiamo che $`m = M \cdot 2^{23}`$.

Sommando i due contributi otteniamo l'identità fondamentale:

```math
I_d = E \cdot 2^{23} + m = E \cdot 2^{23} + M \cdot 2^{23} = (E + M) \cdot 2^{23}
```

In altre parole, **l'intero $`I_d`$ è già uguale alla somma $`(E + M)`$ scalata di un fattore $`2^{23}`$** (cioè in aritmetica in virgola fissa con 23 bit frazionari).

## 3. Dal valore intero $`I_d`$ al $`\log_2\vert{}d\vert{}`$

Applichiamo ora il logaritmo in base 2 alla formula del valore reale $`\vert{}d\vert{}`$:

```math
\log_2\vert{}d\vert{} = \log_2\left((1 + M) \cdot 2^{E - 127}\right) = (E - 127) + \log_2(1 + M)
```

Osserviamo la funzione $`\log_2(1 + M)`$ nell'intervallo $`M \in [0, 1)`$:

* Per $`M = 0`$: $`\log_2(1) = 0`$

* Per $`M \to 1`$: $`\log_2(2) = 1`$

La curva $`\log_2(1 + M)`$ è molto vicina alla retta $`y = M`$: scarta al massimo di circa $`0.086`$ (attorno a $`M \approx 0.44`$). Possiamo quindi riscriverla separando la parte lineare dall'errore:

```math
\log_2(1 + M) = M + \underbrace{\left(\log_2(1 + M) - M\right)}_{\mathcal{E}_{\log}(M)}
```

Sostituendo questa espressione nella formula del logaritmo:

```math
\log_2\vert{}d\vert{} = (E - 127) + M + \mathcal{E}_{\log}(M) = (E + M) - 127 + \mathcal{E}_{\log}(M)
```

Moltiplichiamo entrambi i membri per $`2^{23}`$ per passare alla rappresentazione intera in virgola fissa:

```math
\log_2\vert{}d\vert{} \cdot 2^{23} = \underbrace{(E + M) \cdot 2^{23}}_{I_d} - \underbrace{127 \cdot 2^{23}}_{\text{BIAS\_32}} + \underbrace{\mathcal{E}_{\log}(M) \cdot 2^{23}}_{\text{correzione}} = I_d - \text{BIAS\_32} + \text{correzione}
```

Questa formula dimostra che, a meno di una piccola correzione tabellata, **i bit interi di un `float` sono già il suo logaritmo in base 2**.

## 4. Calcolo delle due tabelle di correzione (`h_log` e `h_exp`)

Poiché $`M`$ ha $`2^{23} = 8\,388\,608`$ valori possibili, non possiamo memorizzare l'errore per ogni singolo valore di $`M`$. Dividiamo invece l'intervallo $`[0, 1)`$ in $`N_T = 2^K`$ celle uniformi (nel codice $`K = 7 \implies N_T = 128`$ voci), indicizzate dai $`K`$ **bit più significativi della mantissa**.

Per la cella $`i`$-esima ($`i \in \{0, 1, \dots, 127\}`$), il punto centrale dell'intervallo è:

```math
x_i = \frac{i + 0.5}{N_T}
```

### A. Tabella del logaritmo (`tab_log`)

Per risparmiare un'operazione a runtime, nella tabella del logaritmo si ingloba direttamente la sottrazione del bias ($`\text{BIAS\_32} = 127 \cdot 2^{23} = 1\,065\,353\,216`$):

```math
\text{tab\_log}[i] = \text{round}\Big(\big(\log_2(1 + x_i) - x_i\big) \cdot 2^{23}\Big) - 127 \cdot 2^{23}
```

A runtime, il calcolo di $`L \approx \log_2\vert{}d\vert{} \cdot 2^{23}`$ si riduce a una singola somma intera:

```math
L = I_d + \text{tab\_log}[i]
```

### B. Tabella dell'esponenziale inverso (`tab_exp`)

Una volta moltiplicato $`L`$ per l'esponente $`p`$, otteniamo $`L_p \approx (p \cdot \log_2\vert{}d\vert{}) \cdot 2^{23}`$. Dobbiamo ora calcolare $`2^{L_p / 2^{23}}`$ per tornare a un `float`.

Scomponiamo $`y = L_p / 2^{23}`$ nella sua parte intera $`E' = \lfloor y \rfloor`$ e nella sua parte frazionaria $`f \in [0, 1)`$:

```math
2^y = 2^{E' + f} = 2^f \cdot 2^{E'}
```

Confrontando con la formula IEEE 754 $`(1 + M_{\text{out}}) \cdot 2^{E_{\text{out}} - 127}`$, ricaviamo che:

* Il nuovo esponente con bias è $`E_{\text{out}} = E' + 127`$.

* La nuova mantissa è $`M_{\text{out}} = 2^f - 1 = f + (2^f - 1 - f)`$.

Moltiplicando per $`2^{23}`$ e sommando esponente e mantissa per ricostruire i bit interi del `float` risultato:

```math
I_{\text{out}} = (E_{\text{out}} + M_{\text{out}}) \cdot 2^{23} = \underbrace{(E' + f) \cdot 2^{23}}_{L_p} + \underbrace{127 \cdot 2^{23}}_{\text{BIAS\_32}} + \underbrace{(2^f - 1 - f) \cdot 2^{23}}_{\text{correzione exp}}
```

Pertanto, la seconda tabella (indicizzata dai $`K`$ bit più alti della parte frazionaria di $`L_p`$) è definita come:

```math
\text{tab\_exp}[i] = \text{round}\Big(\big(2^{x_i} - 1 - x_i\big) \cdot 2^{23}\Big) + 127 \cdot 2^{23}
```

A runtime, ricostruire i bit del `float` risultato richiede di nuovo una sola somma:

```math
I_{\text{out}} = L_p + \text{tab\_exp}[j]
```

## 5. Esempi numerici passo dopo passo

Consideriamo i parametri del codice: $`K = 7`$, $`N_T = 128`$, $`2^{23} = 8\,388\,608`$, $`\text{BIAS\_32} = 1\,065\,353\,216`$.

### Esempio 1: Calcolo di $`\log_2(6.0)`$

1. **Rappresentazione IEEE 754 di $`d = 6.0`$:**

   * $`6.0 = 1.5 \times 2^2 = (1 + 0.5) \cdot 2^{129 - 127}`$

   * Segno $`S = 0`$, Esponente $`E = 129`$, Mantissa $`M = 0.5`$ ($`m = 0.5 \cdot 2^{23} = 4\,194\,304`$).

   * Letto come intero:

     $`\displaystyle I_d = 129 \cdot 2^{23} + 4\,194\,304 = 1\,082\,130\,432 + 4\,194\,304 = 1\,086\,324\,736`$

     *(in esadecimale: `0x40C00000`)*.

2. **Indice nella tabella `tab_log`:**

   * I $`K = 7`$ bit più alti della mantissa ($`M = 0.5 = 0.1000000_2`$) danno l'indice:

     $`\displaystyle i = 64`$

   * Il centro della cella $`64`$ è $`x_{64} = \frac{64.5}{128} \approx 0.503906`$.

   * L'errore precalcolato in quella cella è:

     $`\displaystyle \text{corr} = \text{round}\big((\log_2(1.503906) - 0.503906) \cdot 2^{23}\big) = \text{round}(0.084808 \cdot 8\,388\,608) = 711\,424`$

   * Quindi $`\text{tab\_log}[64] = 711\,424 - 1\,065\,353\,216 = -1\,064\,641\,792`$.

3. **Somma finale e verifica:**

   $`\displaystyle L = I_d + \text{tab\_log}[64] = 1\,086\,324\,736 - 1\,064\,641\,792 = 21\,682\,944`$

   Dividendo per $`2^{23}`$ per leggere il risultato reale:

   $`\displaystyle \frac{21\,682\,944}{8\,388\,608} \approx \mathbf{2.584808}`$

   *(Il valore esatto di $`\log_2(6)`$ è $`\mathbf{2.5849625}`$: l'errore è circa $`1.5 \cdot 10^{-4}`$, dovuto alla correzione costante all'interno della cella; il massimo sull'intero intervallo è $`\approx 1.7 \cdot 10^{-3}`$).*

### Esempio 2: Calcolo completo di $`\vert{}d\vert{}^p`$ con $`d = 6.0`$ e $`p = 0.5`$ (radice quadrata $`\sqrt{6}`$)

Partiamo dal valore $`L = 21\,682\,944`$ appena trovato per $`\log_2(6.0)`$.

1. **Moltiplicazione in virgola fissa per $`p = 0.5`$:**

   * Nel codice $`P = \text{round}(0.5 \cdot 2^{28}) = 134\,217\,728`$.

   * Calcoliamo $`q = \lfloor (L \cdot P) / 2^{32} \rfloor`$:

     $`\displaystyle q = \left\lfloor \frac{21\,682\,944 \cdot 134\,217\,728}{4\,294\,967\,296} \right\rfloor = \lfloor 677\,592.0 \rfloor = 677\,592`$

   * Riportiamo alla scala $`2^{23}`$ moltiplicando per $`16`$:

     $`\displaystyle L_p = 677\,592 \cdot 16 = 10\,841\,472`$

     *(Nota: $`10\,841\,472 / 2^{23} \approx 1.29240`$, che approssima $`\frac{1}{2}\log_2(6) \approx 1.29248`$).*

2. **Indice nella tabella `tab_exp`:**

   * Estraiamo i $`K = 7`$ bit più alti della parte frazionaria di $`L_p`$ (i bit dal 22 al 16 di $`L_p`$):

     $`\displaystyle j = (10\,841\,472 \gg 16) \ \& \ 127 = 165 \ \& \ 127 = 37`$

   * Il centro della cella $`37`$ è $`x_{37} = \frac{37.5}{128} \approx 0.292969`$.

   * La correzione dell'esponenziale in quella cella è:

     $`\displaystyle \text{corr}_{\exp} = \text{round}\big((2^{0.292969} - 1 - 0.292969) \cdot 2^{23}\big) = \text{round}(-0.067810 \cdot 8\,388\,608) = -568\,831`$

   * Quindi $`\text{tab\_exp}[37] = -568\,831 + 1\,065\,353\,216 = 1\,064\,784\,385`$.

3. **Ricostruzione del `float` risultato:**

   $`\displaystyle I_{\text{out}} = L_p + \text{tab\_exp}[37] = 10\,841\,472 + 1\,064\,784\,385 = 1\,075\,625\,857`$

   Interpretando $`1\,075\,625\,857`$ (`0x401CBF81`) come `float` IEEE 754:

   * Esponente: $`\lfloor 1\,075\,625\,857 / 2^{23} \rfloor = 128 \implies 2^{128 - 127} = 2^1`$.

   * Mantissa: $`(1\,075\,625\,857 \bmod 2^{23}) / 2^{23} = 1\,884\,033 / 8\,388\,608 \approx 0.224594`$.

   * Valore finale:

     $`\displaystyle y = (1 + 0.224594) \cdot 2^1 \approx \mathbf{2.44919}`$

   *(Il valore esatto di $`\sqrt{6}`$ è $`\mathbf{2.44949}`$: l'errore è circa $`3 \cdot 10^{-4}`$, cioè risultato corretto fino alla terza cifra decimale, usando solo 3 somme, 1 moltiplicazione intera e 2 letture in tabella).*

## 6. Riduzione dell'errore tramite approssimazione polinomiale

Per ridurre l'errore rispetto alle sole tabelle di lookup esistono **due approcci polinomiali distinti**, ciascuno applicabile sia in andata ($`\text{float} \to \log_2\vert{}d\vert{}`$) sia al ritorno ($`\log_2 \to \text{float}`$):

1. **Approccio Ibrido (Tabella + Polinomio a tratti):** mantiene una piccola tabella per dividere l'intervallo in celle, ma all'interno di ciascuna cella usa una retta o una parabola per correggere lo scostamento $`\delta`$ dal centro.

2. **Approccio Polinomiale Puro (senza tabelle, stile *FlashAttention-4*):** elimina completamente le tabelle di lookup e approssima sia il logaritmo sia l'esponenziale su un singolo intervallo ridotto tramite un polinomio cubico valutato con istruzioni FMA (*Fused Multiply-Add*).

### Metodo A: Tabella + Polinomio a tratti (Piecewise Polynomial)

Il metodo basato esclusivamente sulle tabelle (`tab_log` e `tab_exp`) descritto nella prima parte approssima l'errore con una funzione **costante a tratti** (a gradini): all'interno di ciascuna delle $`128`$ celle, ogni valore riceve esattamente la stessa correzione calcolata al centro $`x_i`$. Questo introduce un piccolo errore residuo dovuto alla distanza $`\delta`$ tra il punto reale e il centro della cella.

Invece di considerare l'errore costante dentro ogni cella $`i`$, possiamo modellare l'andamento della curva all'interno del singolo sotto-intervallo tramite un **polinomio di grado basso** (tipicamente di 1° grado, cioè una retta tangente) in funzione dello scostamento $`\delta`$:

```math
f(x_i + \delta) \approx c_0(i) + c_1(i) \cdot \delta
```

* **Grado 0 (Solo tabella):** usa solo il termine costante $`c_0(i)`$. L'errore decresce linearmente al crescere della tabella ($`\propto 1/N_T`$).

* **Grado 1 (Tabella + Tangente):** aggiunge il termine $`c_1(i) \cdot \delta`$, dove $`c_1(i)`$ è la pendenza (derivata) della funzione nella cella $`i`$. L'errore crolla quadraticamente ($`\propto 1/N_T^2`$).

#### A1. Andata (`float` $`\to \log_2\vert{}d\vert{}`$): Polinomio a tratti per $`\log_2(1 + M)`$

1. **Estrazione di indice ($`i`$) e scostamento ($`\delta`$):**

   * I $`K = 7`$ bit più significativi della mantissa $`m`$ selezionano la cella $`i`$.

   * I restanti $`23 - K = 16`$ bit meno significativi rappresentano lo scostamento $`\delta = M - x_i \in [-\frac{1}{2N_T}, +\frac{1}{2N_T})`$.

2. **Tabelle dei coefficienti (`tab_log_c0` e `tab_log_c1`):**
   Sviluppando $`\mathcal{E}_{\log}(x_i + \delta) = \log_2(1 + x_i + \delta) - (x_i + \delta)`$ attorno al centro $`x_i`$ al primo ordine:

   ```math
   \mathcal{E}_{\log}(x_i + \delta) \approx \underbrace{\big(\log_2(1 + x_i) - x_i\big)}_{c_0^{\log}[i]} + \underbrace{\left(\frac{1}{(1 + x_i)\ln(2)} - 1\right)}_{c_1^{\log}[i]} \cdot \delta
   ```

   Inglobando il bias nella tabella $`c_0`$, a runtime il calcolo di $`L \approx \log_2\vert{}d\vert{} \cdot 2^{23}`$ si esegue con una moltiplicazione e una somma in virgola fissa:

   ```math
   L = I_d + \text{tab\_log\_c0}[i] + \big(\text{tab\_log\_c1}[i] \cdot \delta\big)
   ```

#### A2. Ritorno ($`\log_2 \to \text{float}`$): Polinomio a tratti per $`2^f`$

1. **Estrazione di indice ($`j`$) e scostamento ($`\delta_f`$):**

   * Dopo la moltiplicazione per $`p`$, dai 23 bit frazionari di $`L_p`$ estraiamo i $`K = 7`$ bit più alti per l'indice $`j`$.

   * I restanti $`16`$ bit bassi forniscono lo scostamento dal centro della cella $`\delta_f = f - x_j \in [-\frac{1}{2N_T}, +\frac{1}{2N_T})`$.

2. **Tabelle dei coefficienti (`tab_exp_c0` e `tab_exp_c1`):**
   Sviluppando $`\mathcal{E}_{\exp}(x_j + \delta_f) = 2^{x_j + \delta_f} - 1 - (x_j + \delta_f)`$ attorno a $`x_j`$:

   ```math
   \mathcal{E}_{\exp}(x_j + \delta_f) \approx \underbrace{\big(2^{x_j} - 1 - x_j\big)}_{c_0^{\exp}[j]} + \underbrace{\big(2^{x_j}\ln(2) - 1\big)}_{c_1^{\exp}[j]} \cdot \delta_f
   ```

   Inglobando il bias positivo nella tabella $`c_0`$, a runtime ricostruiamo i bit interi del `float` risultato con:

   ```math
   I_{\text{out}} = L_p + \text{tab\_exp\_c0}[j] + \big(\text{tab\_exp\_c1}[j] \cdot \delta_f\big)
   ```

### Metodo B: Polinomio Cubico Puro senza Tabelle (Stile *FlashAttention-4*)

Questo metodo **non usa alcuna tabella in memoria** e lavora direttamente in virgola mobile (`float`) sfruttando le istruzioni hardware **FMA** ($`a \cdot b + c`$ in un singolo ciclo di clock) e le manipolazioni sui bit IEEE 754 sia per l'andata sia per il ritorno.

#### B1. Andata (`float` $`\to \log_2\vert{}d\vert{}`$): Polinomio cubico per $`\log_2(1 + M)`$

Per calcolare $`\log_2\vert{}d\vert{} = (E - 127) + \log_2(1 + M)`$ senza tabelle:

1. **Estrazione dell'esponente intero $`e`$ e della mantissa normalizzata $`1 + M`$:**

   * Leggendo i bit interi $`I_d`$ del `float` positivo $`\vert{}d\vert{}`$, estraiamo l'esponente reale con uno shift:

     ```math
     e = (I_d \gg 23) - 127
     ```

   * Azzerando i bit dell'esponente e impostandoli a $`127`$ (`(I_d & 0x007FFFFF) | 0x3F800000`), otteniamo direttamente il `float` $`m_{\text{norm}} = 1 + M \in [1.0, 2.0)`$.

2. **Centratura dell'intervallo e valutazione del polinomio cubico:**
   Centriamo $`m_{\text{norm}}`$ attorno al punto medio $`1.5`$ definendo $`f = m_{\text{norm}} - 1.5 = M - 0.5 \in [-0.5, 0.5)`$. Su questo intervallo simmetrico approssimiamo $`\log_2(1.5 + f)`$ con un **polinomio cubico** valutato con lo **schema di Horner** (3 istruzioni FMA):

   ```math
   \log_2(1.5 + f) \approx p_{\log}(f) = L_0 + f \cdot \Big(L_1 + f \cdot \big(L_2 + f \cdot L_3\big)\Big)
   ```

   Dove i coefficienti dello sviluppo attorno a $`1.5`$ (o ottimizzati *minimax* su $`[-0.5, 0.5]`$) sono:

   * $`L_0 = \log_2(1.5) \approx 0.58496250`$

   * $`L_1 = \frac{1}{1.5 \ln 2} \approx 0.96179669`$

   * $`L_2 = -\frac{1}{2 \cdot 1.5^2 \ln 2} \approx -0.32059890`$

   * $`L_3 = \frac{1}{3 \cdot 1.5^3 \ln 2} \approx 0.14248840`$

3. **Somma con l'esponente reale:**
   Convertendo $`e`$ in `float` (o estraendolo tramite sottrazione con numero magico), otteniamo il logaritmo completo in virgola mobile:

   ```math
   L = e + p_{\log}(f) \approx \log_2\vert{}d\vert{}
   ```

   *(Nota: nel calcolo di $`\vert{}d\vert{}^p`$, dopo questo passaggio si moltiplica semplicemente in `float`: $`x = p \cdot L`$).*

#### B2. Ritorno ($`\log_2 \to \text{float}`$): Polinomio cubico per $`2^x`$

Dato $`x = p \cdot L`$, per calcolare $`2^x`$ senza tabelle scomponiamo $`x`$ in una parte intera $`n`$ e una parte frazionaria centrata nell'origine $`f \in [-0.5, 0.5]`$:

```math
2^x = 2^{n + f} = 2^f \cdot 2^n
```

1. **Scomposizione di $`x = n + f`$ con il numero magico (`MAGIC`):**
   Per estrarre $`n = \text{round}(x)`$ senza usare costose istruzioni di conversione `float -> int`, si somma la costante magica $`\text{MAGIC} = 1.5 \cdot 2^{23} = 12\,582\,912.0\text{f}`$:

   * **Somma magica:** $`t = x + \text{MAGIC}`$. Poiché $`1.5 \cdot 2^{23}`$ ha esponente $`23`$, l'allineamento della virgola mobile spinge i bit interi di $`x`$ negli ultimi bit della mantissa di $`t`$, arrotondando automaticamente all'intero più vicino $`n`$.

   * **Estrazione di $`f`$:** sottraendo nuovamente $`\text{MAGIC}`$ si riottiene $`n`$ in formato `float`, da cui si ricava la parte frazionaria centrata:

     $`\displaystyle f = x - (t - \text{MAGIC}) \in [-0.5, 0.5]`$

2. **Approssimazione di $`2^f`$ con Polinomio Cubico Minimax:**
   Su $`f \in [-0.5, 0.5]`$, la curva $`2^f`$ viene approssimata da un **polinomio di 3° grado** valutato con 3 istruzioni FMA concatenate:

   ```math
   2^f \approx p_{\exp}(f) = 1.0 + f \cdot \Big(P_1 + f \cdot \big(P_2 + f \cdot P_3\big)\Big)
   ```

   Dove i coefficienti ottimizzati (*minimax* a errore relativo minimo, con errore massimo $`\approx 10^{-4}`$) sono:

   * $`P_1 \approx 0.693282902`$ ($`\approx \ln 2`$)

   * $`P_2 \approx 0.242210627`$ ($`\approx \frac{(\ln 2)^2}{2}`$)

   * $`P_3 \approx 0.055008691`$ ($`\approx \frac{(\ln 2)^3}{6}`$)

3. **Reinserimento dell'esponente $`n`$ nei bit del `float`:**
   Poiché $`f \in [-0.5, 0.5]`$, il risultato $`p_{\exp}(f) \approx 2^f`$ cade sempre in $`[0.707, 1.414]`$, che ha già un esponente valido nel formato IEEE 754. Shiftando i bit bassi di $`t`$ (che contengono $`n`$) di 23 posizioni a sinistra (`t_bits << 23`) e sommandoli ai bit interi di $`p_{\exp}(f)`$, aggiungiamo $`n`$ al campo esponente del `float`:

   ```math
   I_{\text{out}} = \text{bits}\big(p_{\exp}(f)\big) + (t_{\text{bits}} \ll 23) \implies \text{float}(I_{\text{out}}) = p_{\exp}(f) \cdot 2^n \approx 2^x
   ```

## 7. Confronto pratico negli esempi numerici

Riprendiamo gli stessi due esempi della Sezione 5 confrontando tutti e tre gli approcci:

* **Metodo 1:** Solo Tabelle (Grado 0)

* **Metodo 2A:** Tabella + Polinomio a tratti (Grado 1)

* **Metodo 2B:** Polinomio Cubico Puro senza Tabelle (Stile *FlashAttention-4*)

### Esempio 1: Calcolo di $`\log_2(6.0)`$ (Valore esatto: $`2.58496250`$)

Dati di partenza: $`d = 6.0 = 1.5 \times 2^2 \implies E = 129`$, $`M = 0.5`$, $`I_d = 1\,086\,324\,736`$.

#### Metodo 1: Solo Tabelle (Grado 0)

* Indice $`i = 64`$, centro $`x_{64} = 0.50390625`$, $`\text{tab\_log}[64] = -1\,064\,641\,792`$:

  $`\displaystyle L = 1\,086\,324\,736 - 1\,064\,641\,792 = 21\,682\,944 \implies \frac{L}{2^{23}} \approx \mathbf{2.584808}`$

#### Metodo 2A: Tabella + Polinomio a tratti (Grado 1)

* Scostamento dal centro: $`\delta = M - x_{64} = 0.50000000 - 0.50390625 = -0.00390625`$.

* Pendenza nella cella $`64`$: $`c_1^{\log}[64] = \frac{1}{1.50390625 \cdot \ln 2} - 1 \approx -0.040701`$.

* Correzione lineare: $`\text{round}(-0.040701 \cdot (-0.00390625) \cdot 2^{23}) = +1\,334`$:

  $`\displaystyle L_{\text{polyA}} = 21\,682\,944 + 1\,334 = 21\,684\,278 \implies \frac{L_{\text{polyA}}}{2^{23}} \approx \mathbf{2.584967}`$

  *(Con grado 2 nella cella si ottiene $`\mathbf{2.58496250}`$, esatto fino all'ultimo bit).*

#### Metodo 2B: Polinomio Cubico Puro senza Tabelle

1. **Estrazione di esponente e mantissa:**

   * Esponente reale: $`e = E - 127 = 129 - 127 = 2`$.

   * Mantissa centrata in $`0.5`$: $`f = M - 0.5 = 0.5 - 0.5 = 0.0 \in [-0.5, 0.5]`$.

2. **Valutazione del polinomio cubico per $`\log_2(1.5 + f)`$ attorno a $`f = 0`$:**
   Sviluppando $`\log_2(1.5 + f) = \log_2(1.5) + \frac{1}{1.5 \ln 2} f - \frac{1}{2 \cdot 1.5^2 \ln 2} f^2 + \frac{1}{3 \cdot 1.5^3 \ln 2} f^3`$:

   $`\displaystyle p_{\log}(f) \approx 0.58496250 + f \cdot \Big(0.96179669 + f \cdot \big(-0.32059890 + f \cdot 0.14248840\big)\Big)`$

   Con $`f = 0.0`$, il polinomio restituisce direttamente il termine noto $`0.58496250`$.

3. **Somma con l'esponente intero:**

   $`\displaystyle \log_2(6.0) \approx 2 + 0.58496250 = \mathbf{2.58496250}`$

   *(Con questo sviluppo di Taylor l'errore massimo su tutto l'intervallo $`[0, 1)`$ è $`\approx 6 \cdot 10^{-3}`$, agli estremi; con coefficienti minimax scende a $`\approx 6 \cdot 10^{-4}`$. In entrambi i casi senza alcun accesso alla memoria).*

### Esempio 2: Calcolo completo di $`\sqrt{6}`$ tramite $`2^x`$ con $`x = 0.5 \cdot \log_2(6) \approx 1.29248125`$ (Valore esatto: $`2.4494897`$)

#### Metodo 1: Solo Tabelle (Grado 0)

* Con $`L_p = 10\,841\,472`$, indice $`j = 37`$, $`\text{tab\_exp}[37] = 1\,064\,784\,385`$:

  $`\displaystyle I_{\text{out}} = 10\,841\,472 + 1\,064\,784\,385 = 1\,075\,625\,857 \implies y \approx \mathbf{2.44919}`$

#### Metodo 2A: Tabella + Polinomio a tratti (Grado 1)

* Partendo da $`L_{\text{polyA}} = 21\,684\,278`$ (Esempio 1): $`L_p = \lfloor 21\,684\,278 \cdot 134\,217\,728 / 2^{32} \rfloor \cdot 16 = 677\,633 \cdot 16 = 10\,842\,128`$, indice $`j = 37`$.

* Scostamento dal centro $`x_{37} = 0.29296875`$: $`\delta_f = 0.29248238 - 0.29296875 = -0.00048637`$.

* Pendenza nella cella $`37`$: $`c_1^{\exp}[37] = 2^{0.29296875}\ln 2 - 1 \approx -0.150785`$.

* Correzione lineare: $`\text{round}((-0.150785) \cdot (-0.00048637) \cdot 2^{23}) = +615`$:

  $`\displaystyle I_{\text{out\_polyA}} = 10\,842\,128 + 1\,064\,784\,385 + 615 = 1\,075\,627\,128 \implies y_{\text{polyA}} \approx \mathbf{2.449492}`$

#### Metodo 2B: Polinomio Cubico Puro senza Tabelle

Partiamo da $`x = 1.29248125`$:

1. **Scomposizione tramite `MAGIC` ($`12\,582\,912.0`$):**

   * $`t = 1.29248125 + 12\,582\,912.0 = 12\,582\,913.0`$ (arrotonda $`x`$ all'intero più vicino $`n = 1`$).

   * In esadecimale IEEE 754, $`t = \text{0x4B400001}`$ (l'ultimo bit vale `1`, cioè $`n = 1`$).

   * Parte frazionaria centrata:

     $`\displaystyle f = 1.29248125 - (12\,582\,913.0 - 12\,582\,912.0) = 1.29248125 - 1.0 = \mathbf{0.29248125}`$

2. **Valutazione della cubica con schema di Horner (3 FMA):**

   $`\displaystyle \begin{aligned} p &= ((P_3 \cdot f + P_2) \cdot f + P_1) \cdot f + 1.0 \\ &= ((0.05500869 \cdot 0.29248125 + 0.24221063) \cdot 0.29248125 + 0.69328290) \cdot 0.29248125 + 1.0 \\ &= (0.25829964 \cdot 0.29248125 + 0.69328290) \cdot 0.29248125 + 1.0 \\ &= 0.76883071 \cdot 0.29248125 + 1.0 = \mathbf{1.2248686} \end{aligned}`$

   *(Nota: il valore esatto di $`2^{0.29248125}`$ è $`1.22474487`$).*

3. **Inserimento dell'esponente $`n = 1`$ nei bit di $`p`$:**

   * Bit di $`p = 1.2248686`$: esponente $`127`$ (`0x3F`), mantissa `0x1CC87F` $`\implies \text{0x3F9CC87F}`$.

   * Shift di $`t`$: $`\text{0x4B400001} \ll 23 = \text{0x00800000}`$ (aggiunge $`+1`$ al campo esponente).

   * Somma intera finale:

     $`\displaystyle I_{\text{out\_polyB}} = \text{0x3F9CC87F} + \text{0x00800000} = \text{0x401CC87F}`$

   * Interpretando $`\text{0x401CC87F}`$ come `float` (esponente $`128 \implies 2^1`$, mantissa $`0.2248686`$):

     $`\displaystyle y_{\text{polyB}} = 1.2248686 \cdot 2^1 = \mathbf{2.449737}`$

## 8. Considerazioni architetturali su CPU: Scalare vs SIMD (Caso d'uso: Distanza di Mitchell)

Nel calcolo della **distanza di Mitchell** (metrica di Minkowski):

```math
d_M(x, y) = \left( \sum_{k=1}^{D} \vert{}x_k - y_k\vert{}^p \right)^{1/p}
```

l'elevamento a potenza $`\vert{}d_k\vert{}^p = 2^{p \cdot \log_2\vert{}d_k\vert{}}`$ viene eseguito nel ciclo interno su tutte le $`D`$ componenti, mentre la radice finale $`(\cdot)^{1/p}`$ viene calcolata una sola volta dopo la riduzione. Le prestazioni dei diversi metodi cambiano radicalmente passando dall'esecuzione scalare a quella vettoriale (SIMD).

### Perché il comportamento cambia tra Scalare e SIMD

1. **Esecuzione Scalare (1 `float` alla volta):**
   * **Tabelle (Grado 0 / Grado 1):** risultano spesso molto competitive. Con tabelle piccole ($`512\text{ B} - 1\text{ KB}`$), i dati risiedono stabilmente nella cache L1 della CPU con latenza minima (3–4 cicli) e richiedono solo operazioni intere elementari, risultando spesso più veloci della valutazione sequenziale di due polinomi cubici.

2. **Esecuzione SIMD (AVX2 a 8 `float` / AVX-512 a 16 `float` / NEON a 4 `float`):**
   * **Il collo di bottiglia del `gather` nelle Tabelle:** quando si elaborano 8 o 16 elementi contemporaneamente in un registro vettoriale, ogni corsia ha un indice di tabella diverso. La CPU deve ricorrere a istruzioni di lettura indicizzata (*gather*, es. `vpgatherdd`), che serializzano gli accessi alle porte della cache L1 e introducono elevata latenza, vanificando gran parte del parallelismo SIMD.
   * **Vantaggio del Polinomio Puro (Metodo 2B):** non effettua alcun accesso in memoria. I coefficienti restano nei registri vettoriali e le istruzioni FMA vengono eseguite in parallelo su tutte le corsie contemporaneamente senza stalli.
   * **Ottimizzazione specifica per la distanza di Mitchell:** poiché l'esponente $`p`$ è costante durante il calcolo della distanza, nel Metodo 2B è possibile pre-moltiplicare i coefficienti del polinomio del logaritmo per $`p`$ prima del ciclo interno, risparmiando una moltiplicazione vettoriale per ogni dimensione $`k`$.

### Tabella riassuntiva dei metodi

| Metodo | Accessi in memoria (Tabella) | Operazioni aritmetiche | Precisione tipica (`float` 32-bit) | Comportamento su CPU (Scalare vs SIMD) | 
| ----- | ----- | ----- | ----- | ----- | 
| **1. Solo Tabelle (Grado 0)** | 1 lookup (`512 B`–`1 KB`) | Solo somme/shift interi | $`\sim 9\text{–}10`$ bit ($`\text{err} \approx 1.7 \cdot 10^{-3}`$) | Ottimo in **scalare**; penalizzato in **SIMD** dal *gather* | 
| **2A. Tabella + Polinomio (Grado 1)** | 1 lookup (`1 KB`–`2 KB`) | 1 `MUL` + 1 `ADD` interi | $`\sim 16\text{–}17`$ bit ($`\text{err} \approx 10^{-5}`$) | Alta precisione in **scalare**; penalizzato in **SIMD** dal *gather* | 
| **2B. Polinomio Cubico Puro (FA4)** | **0 (nessuna tabella)** | **3 FMA + 3 somme/shift** | $`\sim 13`$ bit ($`\text{err} \approx 10^{-4}`$ per l'esponenziale; $`\approx 6 \cdot 10^{-4}`$ per il logaritmo con cubica minimax) | **Ideale per SIMD (AVX2 / AVX-512 / NEON)**: vettorizzazione pura senza accessi in memoria |