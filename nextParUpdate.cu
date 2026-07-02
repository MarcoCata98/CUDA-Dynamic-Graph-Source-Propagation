#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <limits.h>
#include "config.h"

#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

uint64_t now_ns() {

#ifdef _WIN32

    static LARGE_INTEGER frequency;
    static int initialized = 0;

    LARGE_INTEGER counter;

    if (!initialized) {
        QueryPerformanceFrequency(&frequency);
        initialized = 1;
    }

    QueryPerformanceCounter(&counter);

    return (uint64_t)((counter.QuadPart * 1000000000ULL) / frequency.QuadPart);

#else

    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);

    return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;

#endif
}

uint64_t tempiSorgentiPar[MAX_NODE];
int tempiCountPar = 0;



// controllo errori CUDA ( come la CudaMalloc, o il lancio del kernel)
#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t err = call;                               \
        if (err != cudaSuccess) {                             \
            printf("CUDA error %s:%d: %s\n",                  \
                   __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(1);                                          \
        }                                                     \
    } while (0)



// ARRAY PREDECESSORI, mantiene i predecessori visitati del nodo generato
typedef struct {
    int values[MAX_PRED];
    int count;
} PredNode;

// aggiunge un nodo predecessore alla lista dei predecessori del nodo generato
// usa count per tenere traccia del primo indice disponibile / dopo l'ultimo scritto
void addPred(PredNode *preds, int value) {

    // non posso avere più di MAX_PRED predecessori
    // per sicurezza farò questo controllo direattmente in Next()
    if (preds->count >= MAX_PRED) {
        printf("Errore: troppi predecessori\n");
        exit(1);
    }

    preds->values[preds->count] = value;
    preds->count++;
}


// Risultato della funzione next(x) -> (y, pred(y) )
// ottengo un nodo y raggiungibile dai visitati x
// e la lista dei predecessori di y tra i visitati x
// oppure End = true se non ho più nodi raggiungibili dai visitati x
typedef struct {
    int node;          // nodo scoperto
    PredNode preds;    // array predecessori
    int numPred;       // numero predecessori
    int isEnd;         // 1 se next ha finito
} NextResult;


// ARRAY SORGENTE, MANTIENE I NODI SORGENTE DA CUI POSSO RAGGIUNGERE UN NODO
// uso count per tenere traccia del primo indice disponibile / dopo l'ultimo scritto
typedef struct {
    int values[MAX_SORGENTI];
    int count;
} Sorgente;


// se value non è presente in sorgenti nodo - la aggiunge
// se è gia presente non fa nulla (controllo duplicati integrato)
void addSorgente(Sorgente *sorgentiNodo, int value) {

    // controllo di non avere troppi nodi sorgente 
    // (al massimo un nodo può avere tutte le sorgenti come nodo sorgente, non di più)
    // faremo questo controllo anche in Next()
    if (sorgentiNodo->count >= MAX_SORGENTI) {
        printf("Errore: troppe sorgenti nel nodo\n");
        exit(1);
    }

    // altrimenti lo aggiunge

    sorgentiNodo->values[sorgentiNodo->count] = value;
    sorgentiNodo->count++;
}


typedef struct {
    int visited[MAX_NODE];       
    int visitedCount;     
    Sorgente sources[MAX_NODE];  // sources[i] = UN ARRAY DI ARRAY SORGENTI (uno per ogni nodo visitato)
    int sorgentiTotali;
} Next_t;


void initNext(Next_t *next, int sorgenti_iniziali[], int numSorgenti) {

    for (int i = 0; i < MAX_NODE; i++) {
        next->visited[i] = 0;
        next->sources[i].count = 0;  
    }

    next->visitedCount = 0;
    next->sorgentiTotali = 0;

    // AGGIUNGO AI NODI SORGENTI UNA SORGENTE = SE STESSO
    for (int i = 0; i < numSorgenti; i++) {
        int s = sorgenti_iniziali[i];

        next->visited[s] = 1;
        next->visitedCount++;

        // LA SORGENTE DI UN NODO ROOT E' SE STESSO (serve al algoritmo per passarlo ai successori)
        addSorgente(&next->sources[s], s);

        next->sorgentiTotali++;
    }
}

// -------------------------------------------------------------
// GENERA IL PROSSIMO NODO RAGGIUNGIBILE DAI VISITATI 



NextResult GeneraSuccessivo(Next_t *next) {

    NextResult result;

    result.node = -1;
    result.preds.count = 0;
    result.numPred = 0;
    result.isEnd = 0;

    // ------------------------------------------------
    // 1. Trovo il nodo visitato con valore massimo
    // ------------------------------------------------

    int maxVisited = -1;

    for (int i = 0; i < MAX_NODE; i++) {
        if (next->visited[i] == 1 && i > maxVisited) {
            maxVisited = i;
        }
    }

    // Se non esistono nodi visitati, lancio un errore
    if (maxVisited == -1) {
        printf("Errore: nessun nodo visitato\n");
        exit(1);
    }

    // ------------------------------------------------
    // 2. Il nuovo nodo generato è maxVisited + 1
    // ------------------------------------------------

    int nuovoNodo = maxVisited + 1;

    if (nuovoNodo >= MAX_NODE) {
        printf("Fine: numero massimo di nodi raggiunto\n");
        result.isEnd = 1;
        return result;
    }

    result.node = nuovoNodo;

    // ------------------------------------------------
    // 3. Costruisco un array temporaneo con solo i nodi visitati
    // ------------------------------------------------
    // ne sceglierò uno sottoinsieme randomico come predecessori del nuovo nodo

    int visitedNodes[MAX_NODE];
    int numVisited = 0;

    for (int i = 0; i <= maxVisited; i++) {
        if (next->visited[i] == 1) {
            visitedNodes[numVisited] = i;
            numVisited++;
        }
    }

    // ------------------------------------------------
    // 4. Probabilità 1/100 di generare una nuova sorgente
    // ------------------------------------------------
    // genero una nuova Sorgente con una certa probabilità

    if (rand() % PROB_NUOVA_SORGENTE == 0 && next->sorgentiTotali < MAX_SORGENTI) {

        result.preds.count = 0;
        result.numPred = 0;
        result.isEnd = 0;

        return result;
    }

    // ------------------------------------------------
    // 5. Scelgo casualmente h predecessori tra i visitati
    // ------------------------------------------------
    // h è il numero di predecessori, scelto casualmente
    // tra 1 <= h <= numVisited <= MAX_PRED


    int maxPredPossibili = numVisited;

    if (maxPredPossibili > MAX_PRED) {
        maxPredPossibili = MAX_PRED;
    }

    // h va da 1 a maxPredPossibili
    int h = 1 + rand() % maxPredPossibili;

    // ------------------------------------------------
    // 6. Mescolo parzialmente visitedNodes e prendo i primi h
    // ------------------------------------------------
    // scelgo randomicamente h predecessori nel vettore dei visitati creato prima
    //  SENZA RIPETIZIONI (l'elemento scelto viene messo in posizione i, e non viene più considerato)

    for (int i = 0; i < h; i++) {

        int j = i + rand() % (numVisited - i);

        int temp = visitedNodes[i];
        visitedNodes[i] = visitedNodes[j];
        visitedNodes[j] = temp;

        addPred(&result.preds, visitedNodes[i]);
    }

    result.numPred = result.preds.count;
    result.isEnd = 0;

    return result;
}


// ----------------------------------------------------------------------------------------


// DEBUG: STAMPA IL RISULATO DI UNA GENERAZIONE next() -> (y, pred(y))
void printPredList(PredNode *preds) {

    printf("{");

    for (int i = 0; i < preds->count; i++) {
        printf("%d", preds->values[i]);

        if (i < preds->count - 1) {
            printf(", ");
        }
    }

    printf("}");
}

void printSorgentiList(Sorgente *sorgentiNodo) {

    printf("{");

    for (int i = 0; i < sorgentiNodo->count; i++) {
        printf("%d", sorgentiNodo->values[i]);

        if (i < sorgentiNodo->count - 1) {
            printf(", ");
        }
    }

    printf("}");
}



//--------------------------------------------------------------------------------

// DEFINISCO IL KERNEL DA LANCIARE


// Adesso passo al kernel 
// array dei predecessori
// array delle sorgenti solo dei predecessori
// array presence per tenere traccia delle sorgenti già aggiunte
// mark = identificatore iterazione corrente, da usare su presence
// array output = la GPU farà direttamente l'estrazione delle sorgenti da presence
__global__ void marcaSorgentiKernel(PredNode preds,Sorgente *sources,int *presence,int mark,Sorgente *output) {
    
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    int total = preds.count * MAX_SORGENTI; //totale treads = totale elementi sorgenti dei predecessori

    if (tid < total) {

        // sempre un thread per ogni sorgente dei predecessori 
        // ogni thread coordinate => (predIndex (predecessore), sourceIndex (sorgente del predecessore))
        int predIndex = tid / MAX_SORGENTI;
        int sourceIndex = tid % MAX_SORGENTI;

        // prendo solo i valori validi, cioè se in una lista sorgente di un predecessore 
        // ho 3 sorgenti, guardo solo le posizioni 0,1,2 del vettore sorgenti
        if (sourceIndex < sources[predIndex].count) {

            // OGNI THREAD LEGGE IL SUO VALORE SORGENTE DEL SUO PREDECESSORE
            int sorgente = sources[predIndex].values[sourceIndex];
            // es. un thread legge sorgente = 5, 5 allora sarà una sorgente da aggiungere al nuovo nodo generato
        
            // allora il thread va in presence[5] = mark, segna che la sorgente 5 è da mettere
            // alle sorgenti del nuovo nodo generato

            // se ho 2 thread che leggono 5, entrambi andranno a scrivere il mark in presence[5]

            // AtomicExch è efficiente => se un thread ha gia scritto il mark in presence[5]
            // l'altro thread non lo scriverà un altra volta, risparmiando tempo
            int old = atomicExch(&presence[sorgente], mark);

            // e ritorna il vecchio valore di presence[5] prima della scrittura
            // se in presence[5] c'era -1 , scrive 5 e ritorna -1
            // se in presence[5] c'era 5, non fa nulla e ritorna 5
            if (old != mark) {
                // se è la prima volta che un thread scrive il mark in presence[5] -> -1 != 5 vero

                // DIRETTAMENTE IL THREAD (GPU) AGGIUNGE ALL OUTPUT LA SORGENTE 5
                // COSTRUENDO COSI' LA LISTA DELLE SORGENTI DEL NUOVO NODO GENERATO SENZA DUPLICATI
                int pos = atomicAdd(&output->count, 1); //ogni nuovo sorgente trovato viene messo in una posizione
                if (pos < MAX_SORGENTI) {
                    output->values[pos] = sorgente; // aggiungo la sorgente 5 al vettore output in quella posizione
                }
                    // non uso addSorgente() perchè è una funzione CPU, qui siamo in GPU
            }
        }
    }
}

// prende sempre lo stato Next_t e il nodo generato a questa iterazione
void calcolaSorgentiCuda(Next_t *nextState, NextResult *result) {

    // static permette di non deallocare e riallocare questi valori quando termina la funzione
    static Sorgente *d_sources = NULL;
    static int *d_presence = NULL;
    static Sorgente *d_output = NULL;

    static int initialized = 0; // I VETTORI SARANNO CARICATI IN GPU SOLO AL PRIMO PASSAGGIO
    static int mark = 1; // il primo mark utilizzato è l'iterazione 1

    // solo alla prima iterazione
    if (!initialized) {

        // alloco in gpu lo spazio per contenere i vettori sorgenti dei predecessori, presence e output

        CUDA_CHECK(cudaMalloc((void**)&d_sources, MAX_PRED * sizeof(Sorgente)));

        CUDA_CHECK(cudaMalloc((void**)&d_presence, MAX_NODE * sizeof(int)));

        CUDA_CHECK(cudaMalloc((void**)&d_output, sizeof(Sorgente)));

        CUDA_CHECK(cudaMemset(d_presence, 0, MAX_NODE * sizeof(int))); // inizializzo presence a 0
        // per questo il mark inziale è uguale 1, tutto ciò diverso da 1 non è una sorgente segnata

        initialized = 1;
    }

    //-----------------------------------------------------------------------------

    // L'UNICO ARRAY CHE PASSO A OGNI ITERAZIONE E' L'ARRAY DEI PREDECESSORI, CHE CAMBIA OGNI VOLTA

    // creo l'array con i vettori sorgenti dei predecessori tutti concatenati per passarli alla GPU
    Sorgente h_predSources[MAX_PRED];

    // lo vado a creare prendendo solo i predecessori del nodo generato
    for (int p = 0; p < result->preds.count; p++) {

        int pred = result->preds.values[p];

        h_predSources[p] = nextState->sources[pred]; // ogni predecessore ha un oggetto/vettore Sorgente
    }

    // e lo copio in GPU
    CUDA_CHECK(cudaMemcpy(d_sources,h_predSources,result->preds.count * sizeof(Sorgente),cudaMemcpyHostToDevice));

    //--------------------------------------------------------------------------

    // e resetto l'array output in GPU a 0, così la gpu può scriverci dentro le nuove sorgenti
    CUDA_CHECK(cudaMemset(d_output,0,sizeof(Sorgente)));

    //---------------------------------------------------------------------------

    // LANCIO IL KERNEL

    int threadsPerBlock = 256;

    int totalThreads = result->preds.count * MAX_SORGENTI;

    int blocks = (totalThreads + threadsPerBlock - 1) / threadsPerBlock;

    marcaSorgentiKernel<<<blocks, threadsPerBlock>>>(result->preds,d_sources,d_presence,mark,d_output );

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaDeviceSynchronize());

    //---------------------------------------------------------------------------

    CUDA_CHECK(cudaMemcpy(&nextState->sources[result->node],d_output,sizeof(Sorgente),cudaMemcpyDeviceToHost));

    mark++;

    //----------------------------------------------------------------------------

    /*
        Caso molto raro: se mark va troppo avanti,
        resettiamo presence e ripartiamo da 1.
        Serve solo per evitare overflow dopo moltissime iterazioni.
    */
    if (mark == INT_MAX) {
        CUDA_CHECK(cudaMemset(d_presence, 0, MAX_NODE * sizeof(int)));
        mark = 1;
    }
}






NextResult next(Next_t *nextState) {

    NextResult result = GeneraSuccessivo(nextState); // passo lo stato corrente Next_t


    // se il risultato è END non ho più nodi da aggiungere ai visitati
    if (result.isEnd == 1) {
        printf("next() -> END: nessun nuovo nodo raggiungibile\n");
        return result;
    }

    // Aggiorno lo stato:
    // aggiungo il nodo scoperto ai visitati
    nextState->visited[result.node] = 1;
    nextState->visitedCount++;

    //------------------------------------------------

    // PARTE PARALLELA

    uint64_t start_ns = now_ns();

    // Caso h = 0:
    // il nodo non ha predecessori, quindi è una nuova sorgente

    if (result.preds.count == 0) {
        
        nextState->sources[result.node].count = 0;
        addSorgente(&nextState->sources[result.node], result.node);

        nextState->sorgentiTotali++;

    } else {

        // Caso normale:

        calcolaSorgentiCuda(nextState, &result);
    }

    uint64_t end_ns = now_ns();

    tempiSorgentiPar[tempiCountPar] = end_ns - start_ns;
    tempiCountPar++;

    // -----------------------------------------------
    // Debug stampa nodo, predecessori e sorgenti
    
    if (nextState->visitedCount % 1000 == 0) {
        printf("Visitati: %d\n", nextState->visitedCount);
    }

    return result;
}


void salvaTempiPar(const char *filename) {

    FILE *fp = fopen(filename, "w");

    if (fp == NULL) {
        printf("Errore apertura file tempi paralleli\n");
        return;
    }

    fprintf(fp, "step,time_ns\n");

    for (int i = 0; i < tempiCountPar; i++) {
        fprintf(fp, "%d,%llu\n", i, (unsigned long long)tempiSorgentiPar[i]);
    }

    fclose(fp);
}