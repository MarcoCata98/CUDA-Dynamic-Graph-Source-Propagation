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


// controllo errori CUDA
#define CUDA_CHECK(call)                                          \
    do {                                                          \
        cudaError_t err = call;                                   \
        if (err != cudaSuccess) {                                 \
            printf("CUDA error %s:%d: %s\n",                      \
                   __FILE__, __LINE__, cudaGetErrorString(err));  \
            exit(1);                                              \
        }                                                         \
    } while (0)


// ARRAY PREDECESSORI, mantiene i predecessori visitati del nodo generato
typedef struct {
    int values[MAX_PRED];
    int count;
} PredNode;


// aggiunge un nodo predecessore alla lista dei predecessori del nodo generato
void addPred(PredNode *preds, int value) {

    if (preds->count >= MAX_PRED) {
        printf("Errore: troppi predecessori\n");
        exit(1);
    }

    preds->values[preds->count] = value;
    preds->count++;
}


// Risultato della funzione next(x) -> (y, pred(y))
typedef struct {
    int node;          // nodo scoperto
    PredNode preds;    // array predecessori
    int numPred;       // numero predecessori
    int isEnd;         // 1 se next ha finito
} NextResult;


// ARRAY SORGENTE, mantiene i nodi sorgente da cui posso raggiungere un nodo
typedef struct {
    int values[MAX_SORGENTI];
    int count;
} Sorgente;


// aggiunge una sorgente al nodo
void addSorgente(Sorgente *sorgentiNodo, int value) {

    if (sorgentiNodo->count >= MAX_SORGENTI) {
        printf("Errore: troppe sorgenti nel nodo\n");
        exit(1);
    }

    sorgentiNodo->values[sorgentiNodo->count] = value;
    sorgentiNodo->count++;
}


// STATO DELLA COMPUTAZIONE
typedef struct {
    int visited[MAX_NODE];
    int visitedCount;
    Sorgente sources[MAX_NODE];
    int sorgentiTotali;
} Next_t;


// INIZIALIZZAZIONE
void initNext(Next_t *next, int sorgenti_iniziali[], int numSorgenti) {

    for (int i = 0; i < MAX_NODE; i++) {
        next->visited[i] = 0;
        next->sources[i].count = 0;
    }

    next->visitedCount = 0;
    next->sorgentiTotali = 0;

    for (int i = 0; i < numSorgenti; i++) {
        int s = sorgenti_iniziali[i];

        next->visited[s] = 1;
        next->visitedCount++;

        addSorgente(&next->sources[s], s);

        next->sorgentiTotali++;
    }
}


// -------------------------------------------------------------
// GENERA IL PROSSIMO NODO RAGGIUNGIBILE DAI VISITATI
// -------------------------------------------------------------

NextResult GeneraSuccessivo(Next_t *next) {

    NextResult result;

    result.node = -1;
    result.preds.count = 0;
    result.numPred = 0;
    result.isEnd = 0;

    int maxVisited = -1;

    for (int i = 0; i < MAX_NODE; i++) {
        if (next->visited[i] == 1 && i > maxVisited) {
            maxVisited = i;
        }
    }

    if (maxVisited == -1) {
        printf("Errore: nessun nodo visitato\n");
        exit(1);
    }

    int nuovoNodo = maxVisited + 1;

    if (nuovoNodo >= MAX_NODE) {
        printf("Fine: numero massimo di nodi raggiunto\n");
        result.isEnd = 1;
        return result;
    }

    result.node = nuovoNodo;

    int visitedNodes[MAX_NODE];
    int numVisited = 0;

    for (int i = 0; i <= maxVisited; i++) {
        if (next->visited[i] == 1) {
            visitedNodes[numVisited] = i;
            numVisited++;
        }
    }

    if (rand() % PROB_NUOVA_SORGENTE == 0 &&
        next->sorgentiTotali < MAX_SORGENTI) {

        result.preds.count = 0;
        result.numPred = 0;
        result.isEnd = 0;

        return result;
    }

    int maxPredPossibili = numVisited;

    if (maxPredPossibili > MAX_PRED) {
        maxPredPossibili = MAX_PRED;
    }

    int h = 1 + rand() % maxPredPossibili;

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


// -------------------------------------------------------------
// DEBUG
// -------------------------------------------------------------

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








//-------------------------------------------------------------
// CUDA
//-------------------------------------------------------------


// rimangono allocate (come variabili globali), so sempre che valore è cudaInitialized e cudaMark


static Sorgente *d_allSources = NULL;    // matrice di vettori Sorgente per ogni nodo
static int *d_presence = NULL;           // vettore per marcare le presenze delle Sorgenti del nuovo nodo
static int cudaInitialized = 0;          // determina l'inizializzazione per il primo ciclo di next()
static int cudaMark = 1;                 // il primo ciclo di next ha mark = 1, sopra gli 0


// -------------------------------------------------------------
// INIZIALIZZAZIONE CUDA
// -------------------------------------------------------------

//se è la prima iterazione di next(), vengono allocate tutte le strutture in GPU
void initCudaSources(Next_t *nextState) {

    if (!cudaInitialized) {

        // MATRICE GRANDE, PER OGNI NODO HO UN VETTORE DI SORGENTI
        CUDA_CHECK(cudaMalloc((void**)&d_allSources,MAX_NODE * sizeof(Sorgente))); 

        // inizializzo a 0 tutta la matrice, così tutti i nodi partono con sorgenti vuote
        CUDA_CHECK(cudaMemset(d_allSources,0,MAX_NODE * sizeof(Sorgente)));
        
        // alla prima iterazione avrò inserito SOLO LE SORGENTI INIZIALI (Root di partenza)
        for (int i = 0; i < MAX_NODE; i++) {
            // vado a toccare solo i nodi iniziali, che hanno se stessi come sorgente (count = 1)
            if (nextState->sources[i].count > 0) { 
                CUDA_CHECK(cudaMemcpy(d_allSources + i,&nextState->sources[i],sizeof(Sorgente),cudaMemcpyHostToDevice));
            }
        }
        // quindi tutte le liste sorgenti saranno vuote (tutti 0)
        // tranne nella lista sorgente dei nodi iniziali, che avranno 1 nella loro stessa pozione
        // e tutto il resto inizializzato come 0 (perchè ho fatto memset a 0)

        //-------------------

        // VETTORE DI PRESENCE, MARK QUALI SONO LE SORGENTI DEL NUOVO NODO
        CUDA_CHECK(cudaMalloc((void**)&d_presence,MAX_NODE * sizeof(int)));

        // e inzializzo presence a 0, per la prima iterazione mark = 1 
        CUDA_CHECK(cudaMemset(d_presence, 0, MAX_NODE * sizeof(int) )); // la cpu solo la prima volta

        cudaInitialized = 1;
    }
}





// nuovoNodo = nodo generato 
// preds = predecessori del nuovo nodo
// allSources = è la matrice di vettori Sorgente per ogni nodo, residente in GPU

// QUINDI LO SCOPO DEL KERNEL E' UNIRE TUTTE LE SORGENTI DEI PREDECESSORI DEL NUOVO NODO
// E SCRIVERLE DIRETTAMENTE NEL VETTORE allSources[nuovoNodo] IN GPU, SENZA COPIARE NULLA SULLA CPU
__global__ void marcaSorgentiKernel(PredNode preds,Sorgente *allSources,int nuovoNodo,int *presence,int mark) {
    
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    int total = preds.count * MAX_SORGENTI;

    if (tid < total) {

       
        int predIndex = tid / MAX_SORGENTI;
        int sourceIndex = tid % MAX_SORGENTI;

        
        int pred = preds.values[predIndex];

        if (sourceIndex < allSources[pred].count) {

            int sorgente = allSources[pred].values[sourceIndex];


            int old = atomicExch(&presence[sorgente], mark);

            if (old != mark) {

                int pos = atomicAdd(&allSources[nuovoNodo].count,1);

                if (pos < MAX_SORGENTI) {
                    allSources[nuovoNodo].values[pos] = sorgente; // es. nodo5 : [0,2,4]
                    // non uso addSorgente() perchè è una funzione CPU, qui siamo in GPU
                }

                // qui rimane tutto uguale, solo che non metto la sorgente in output
                // ma in allSources che rimarrà salvata in GPU

            }
        }
    }
}


// -------------------------------------------------------------
// CALCOLO SORGENTI CUDA
// -------------------------------------------------------------

void calcolaSorgentiCuda(Next_t *nextState, NextResult *result) {

    initCudaSources(nextState); //esegue solo alla prima iterazione

    
    int totalThreads = result->preds.count * MAX_SORGENTI;
    int threadsPerBlock = 256;
    int blocks = (totalThreads + threadsPerBlock - 1) / threadsPerBlock;

    
    marcaSorgentiKernel<<<blocks, threadsPerBlock>>>(result->preds,d_allSources,result->node,d_presence,cudaMark);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // L'UNICA CHE FACCIO A OGNI ITERAZIONE E' RECUPERARE IL VETTORE SORGENTI DEL NUOVO NODO
    // E AGGIORNA DIRETTAMENTE LA MATRICE IN CPU (NELLO STATO Next_t)
    CUDA_CHECK(cudaMemcpy(&nextState->sources[result->node],d_allSources + result->node,sizeof(Sorgente),cudaMemcpyDeviceToHost));

    cudaMark++;


    //----------------------------------------------------

    /*
        Protezione contro overflow del mark.
    */
    if (cudaMark == INT_MAX) {

        CUDA_CHECK(cudaMemset(d_presence,0,MAX_NODE * sizeof(int)));
        cudaMark = 1;
    }
}

// CAMBIA SOLO UNA COSA IN NEXT(), FACEVA
//  - SE h > 0, CHIAMAVA calcolaSorgentiCuda() 
//  - SE h = 0, NON CHIAMAVA LA GPU, 
// E ADESSO E' UN PROBLEMA PERCHE' LA MATRICE CON TUTTE LE SORGENTI E' IN GPU

// QUINDI SE h = 0, NEXT() CHIAMA QUESTA FUNZIONE CHE AGGIORNA LA MATRICE IN GPU
// dicendo che è nata una nuova sorgente, quindi aggiorna la sua lista sorgenti mettendo (mette se stessa)
void aggiornaNodoCuda(Next_t *nextState, int node) {

    initCudaSources(nextState);

    CUDA_CHECK(cudaMemcpy(d_allSources + node,&nextState->sources[node],sizeof(Sorgente),cudaMemcpyHostToDevice));
}



// -------------------------------------------------------------
// NEXT PARALLELA
// -------------------------------------------------------------

// FUNZIONE DI DEBUG STAMPA

void printVisitedList(Next_t *nextState) {

    printf("{");

    int first = 1;

    for (int i = 0; i < MAX_NODE; i++) {

        if (nextState->visited[i] == 1) {

            if (!first) {
                printf(", ");
            }

            printf("%d", i);
            first = 0;
        }
    }

    printf("}");
}

void salvaDebugSuFile(const char *filename, Next_t *nextState,NextResult *result, int iterazione) {
    FILE *fp = fopen(filename, "a");

    if (fp == NULL) {
        printf("Errore apertura file debug\n");
        return;
    }

    fprintf(fp, "\n==================================================\n");
    fprintf(fp, "ITERAZIONE %d\n", iterazione);
    fprintf(fp, "==================================================\n");

    fprintf(fp, "Nodo generato: %d\n", result->node);

    fprintf(fp, "Predecessori (%d): {", result->preds.count);

    for (int i = 0; i < result->preds.count; i++) {

        fprintf(fp, "%d", result->preds.values[i]);

        if (i < result->preds.count - 1) {
            fprintf(fp, ", ");
        }
    }

    fprintf(fp, "}\n");

    fprintf(
        fp,
        "Sorgenti calcolate (%d): {",
        nextState->sources[result->node].count
    );

    for (int i = 0;
         i < nextState->sources[result->node].count;
         i++) {

        fprintf(
            fp,
            "%d",
            nextState->sources[result->node].values[i]
        );

        if (i < nextState->sources[result->node].count - 1) {
            fprintf(fp, ", ");
        }
    }

    fprintf(fp, "}\n");

    fprintf(
        fp,
        "Nodi visitati (%d): {",
        nextState->visitedCount
    );

    int first = 1;

    for (int i = 0; i < MAX_NODE; i++) {

        if (nextState->visited[i] == 1) {

            if (!first) {
                fprintf(fp, ", ");
            }

            fprintf(fp, "%d", i);
            first = 0;
        }
    }

    fprintf(fp, "}\n");

    if (result->preds.count == 0) {
        fprintf(fp, "Tipo nodo: nuova sorgente\n");
    } else {
        fprintf(fp, "Tipo nodo: nodo con predecessori\n");
    }

    fprintf(fp, "==================================================\n");

    fclose(fp);
}



NextResult next(Next_t *nextState) {

    NextResult result = GeneraSuccessivo(nextState);

    if (result.isEnd == 1) {
        printf("next() -> END: nessun nuovo nodo raggiungibile\n");
        return result;
    }

    nextState->visited[result.node] = 1;
    nextState->visitedCount++;

    uint64_t start_ns = now_ns();

    /*
        Caso h = 0:
        il nodo non ha predecessori, quindi è una nuova sorgente.
    */
    if (result.preds.count == 0) {

        // SE NASCE UNA NUOVA SORGENTE, CHIAMA LA GPU PER FARGLI AGGIORNARE LA SUA LISTA SORGENTI (è salvata in GPU)

        // aggiorna lo stato attuale localmente Next_t, e poi aggiorna la matrice in GPU
        nextState->sources[result.node].count = 0;
        addSorgente(&nextState->sources[result.node],result.node);
        nextState->sorgentiTotali++;


        aggiornaNodoCuda(nextState, result.node);

    } else {

        calcolaSorgentiCuda(nextState, &result);
    }

    uint64_t end_ns = now_ns();

    tempiSorgentiPar[tempiCountPar] = end_ns - start_ns;
    tempiCountPar++;

    //-------------------------------------------------
    // DEBUG STAMPA
    //-------------------------------------------------

    salvaDebugSuFile(
        "debug_grafo.txt",
        nextState,
        &result,
        tempiCountPar
    );

    printf("\n==================================================\n");
    printf("ITERAZIONE %d\n", tempiCountPar);
    printf("==================================================\n");

    printf("Nodo generato: %d\n", result.node);

    printf("Predecessori (%d): ", result.preds.count);
    printPredList(&result.preds);
    printf("\n");

    printf("Sorgenti calcolate (%d): ",
        nextState->sources[result.node].count);
    printSorgentiList(&nextState->sources[result.node]);
    printf("\n");

    printf("Nodi visitati (%d): ", nextState->visitedCount);
    printVisitedList(nextState);
    printf("\n");

    if (result.preds.count == 0) {
        printf("Tipo nodo: nuova sorgente\n");
    } else {
        printf("Tipo nodo: nodo con predecessori\n");
    }

    printf("==================================================\n");


    //-------------------------------------------------------------------
    //-------------------------------------------------------------------

    return result;
}


// -------------------------------------------------------------
// SALVA TEMPI
// -------------------------------------------------------------

void salvaTempiPar(const char *filename) {

    FILE *fp = fopen(filename, "w");

    if (fp == NULL) {
        printf("Errore apertura file tempi paralleli\n");
        return;
    }

    fprintf(fp, "step,time_ns\n");

    for (int i = 0; i < tempiCountPar; i++) {
        fprintf(fp, "%d,%llu\n",
                i,
                (unsigned long long)tempiSorgentiPar[i]);
    }

    fclose(fp);
}