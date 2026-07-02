#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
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
    // controllando di non superare il numero massimo di sorgenti totali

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

// passo il vettore dei predecessori del nodo appena scoperto,
// la matrice dei sorgenti (un vettore per ogni nodo visitato)
// e il vettore di presenza che andrà scritto da ogni thread (inizializzato a 0)


__global__ void marcaSorgentiKernel(PredNode preds, Sorgente *sources, int *presence) {
    
    int tid = blockIdx.x * blockDim.x + threadIdx.x;  
    int total = preds.count * MAX_SORGENTI; // mando solo le sources dei predecessori, non tutte
    
    // quindi al massimo facciamo lavorare total threads
    if (tid < total) {
       
        int predIndex = tid / MAX_SORGENTI;       
        int sourceIndex = tid % MAX_SORGENTI;

        if (sourceIndex < sources[predIndex].count) {

            int sorgente = sources[predIndex].values[sourceIndex];

            presence[sorgente] = 1; 
        }
    }
}

// Funzione che gestisce la memoria, istanzia presence e lancia il kernel
void calcolaSorgentiCuda(Next_t *nextState, NextResult *result) {

// ALLOCAZIONE IN MEMORIA VRAM, TRAMITE CudaMalloc e CudaMemcpy

// puntatore di riferimento alla memoria della GPU
   Sorgente *d_sources; //riferimento cpu di PredSources
   int *d_presence;

// array CPU che contiene SOLO le sorgenti dei predecessori
   Sorgente h_predSources[MAX_PRED];  // matrice liste sorgenti solo dei nodi predecessori

   int h_presence[MAX_NODE];

// VIENE CREATO L'ARRAY DA INVIARE ALLA GPU, METTE LE SORGENTI DEI PREDECESSORI UNO DOPO L'ALTRO
// ho 3 predecessori, a b c  h_predSouces = {sa1,sa2,sa3,sb1,sc1,sc2,sc3} 
    for (int p = 0; p < result->preds.count; p++) {

        int pred = result->preds.values[p];

        h_predSources[p] = nextState->sources[pred];
    }


// Alloco in memoria GPU lo spazio per PredSources e presence
    CUDA_CHECK(cudaMalloc((void**)&d_sources, result->preds.count * sizeof(Sorgente)));
    

// Ricopio i dati di PredSources dalla CPU alla GPU
    CUDA_CHECK(cudaMemcpy(d_sources,h_predSources, result->preds.count * sizeof(Sorgente),cudaMemcpyHostToDevice));

// Imposto il vettore precense tutto a 0 in memoria GPU 
    CUDA_CHECK(cudaMalloc((void**)&d_presence, MAX_NODE * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_presence, 0, MAX_NODE * sizeof(int)));


    int threadsPerBlock = 256; // valore standard per blocco
    int totalThreads = result->preds.count * MAX_SORGENTI;  // thread totali = predecessori * max sorgenti
    int blocks = (totalThreads + threadsPerBlock - 1) / threadsPerBlock; // n blocchi = tot / th x blocco

// LANCIO IL KERNEL, PASSO I PUNTATORI PER ACCEDERE AI DATI IN MEMORIA GPU
    marcaSorgentiKernel<<<blocks, threadsPerBlock>>>(result->preds,d_sources,d_presence);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize()); // CPU ATTENDE GPU

// RICOPIO IN RAM LA PRESENCE SCRITTA
    CUDA_CHECK(cudaMemcpy(h_presence,d_presence,MAX_NODE * sizeof(int),cudaMemcpyDeviceToHost));

    // inzio a contarte i nuovi sorgenti del nodo result
    nextState->sources[result->node].count = 0;

    // SCANSIONE IN CPU DELLA PRESENCE O(N)
    for (int s = 0; s < MAX_NODE; s++) {
        // se presence[s] == 1 allora c'era almeno un thread con sorgente quel nodo nel suo source
        if (h_presence[s] == 1) {  
            addSorgente(&nextState->sources[result->node], s); // aggiungo il nodo s al sorgente del nodo
        }
    }

// Libero memoria GPU
    CUDA_CHECK(cudaFree(d_sources));
    CUDA_CHECK(cudaFree(d_presence));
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