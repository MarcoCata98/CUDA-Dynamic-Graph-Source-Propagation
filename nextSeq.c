#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "config.h"

#include <stdint.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

// FUNZIONE TIMER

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

uint64_t tempiSorgentiSeq[MAX_NODE];
int tempiCountSeq = 0;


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


// aggiunge una sorgente solo se non è già presente
void addSorgente(Sorgente *sorgentiNodo, int value) {

    // controllo duplicati
    for (int i = 0; i < sorgentiNodo->count; i++) {
        if (sorgentiNodo->values[i] == value) {
            return;
        }
    }

    // controllo spazio disponibile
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

    int sorgentiTotali;      // numero totale di sorgenti create fino ad ora

    Sorgente sources[MAX_NODE];  // sources[i] = sorgenti del nodo i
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

        if (s < 0 || s >= MAX_NODE) {
            printf("Errore: sorgente iniziale fuori limite\n");
            exit(1);
        }

        next->visited[s] = 1;
        next->visitedCount++;

        // la sorgente di un nodo root è se stesso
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

    // ------------------------------------------------
    // 1. Trovo il nodo visitato con valore massimo
    // ------------------------------------------------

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
    // 3. Costruisco un array temporaneo con i nodi visitati
    // ------------------------------------------------

    int visitedNodes[MAX_NODE];
    int numVisited = 0;

    for (int i = 0; i <= maxVisited; i++) {
        if (next->visited[i] == 1) {
            visitedNodes[numVisited] = i;
            numVisited++;
        }
    }

    // ------------------------------------------------
    // 4. Probabilità di generare una nuova sorgente
    // ------------------------------------------------
    // genero una nuova sorgente solo se non ho superato MAX_SORGENTI

    if ((rand() % PROB_NUOVA_SORGENTE == 0) &&
        next->sorgentiTotali < MAX_SORGENTI) {

        result.preds.count = 0;
        result.numPred = 0;
        result.isEnd = 0;

        return result;
    }

    // ------------------------------------------------
    // 5. Scelgo casualmente h predecessori tra i visitati
    // ------------------------------------------------

    int maxPredPossibili = numVisited;

    if (maxPredPossibili > MAX_PRED) {
        maxPredPossibili = MAX_PRED;
    }

    if (maxPredPossibili <= 0) {
        result.isEnd = 1;
        return result;
    }

    // h va da 1 a maxPredPossibili
    int h = 1 + rand() % maxPredPossibili;

    // ------------------------------------------------
    // 6. Mescolo parzialmente visitedNodes e prendo i primi h
    // ------------------------------------------------
    // così scelgo h predecessori randomici senza ripetizioni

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


// -------------------------------------------------------------
// NEXT SEQUENZIALE
// -------------------------------------------------------------

NextResult next(Next_t *nextState) {

    NextResult result = GeneraSuccessivo(nextState);

    if (result.isEnd == 1) {
        printf("next() -> END: nessun nuovo nodo raggiungibile\n");
        return result;
    }

    // aggiungo il nodo scoperto ai visitati
    nextState->visited[result.node] = 1;
    nextState->visitedCount++;

    // ------------------------------------------------
    // CALCOLO SORGENTI - VERSIONE SEQUENZIALE
    // ------------------------------------------------

    uint64_t start_ns = now_ns();

    if (result.preds.count == 0) {

        // Caso h = 0:
        // il nodo non ha predecessori, quindi è una nuova sorgente
        nextState->sources[result.node].count = 0;
        addSorgente(&nextState->sources[result.node], result.node);

        nextState->sorgentiTotali++;

    } else {

        // Caso normale:
        // sources[result.node] =
        // unione delle sources dei predecessori

        nextState->sources[result.node].count = 0;

        for (int p = 0; p < result.preds.count; p++) {

            int pred = result.preds.values[p];

            for (int i = 0; i < nextState->sources[pred].count; i++) {

                int sorgenteDaAggiungere = nextState->sources[pred].values[i];

                addSorgente(
                    &nextState->sources[result.node],
                    sorgenteDaAggiungere
                );
            }
        }
    }

    uint64_t end_ns = now_ns();

    tempiSorgentiSeq[tempiCountSeq] = end_ns - start_ns;
    tempiCountSeq++;

    // ------------------------------------------------
    // DEBUG
    // ------------------------------------------------

    if (nextState->visitedCount % 1000 == 0) {
        printf("Visitati: %d\n", nextState->visitedCount);
    }

    return result;
}


// -------------------------------------------------------------
// MAIN DI TEST
// -------------------------------------------------------------

void salvaTempiSeq(const char *filename) {

    FILE *fp = fopen(filename, "w");

    if (fp == NULL) {
        printf("Errore apertura file tempi\n");
        return;
    }

    fprintf(fp, "step,time_ns\n");

    for (int i = 0; i < tempiCountSeq; i++) {
        fprintf(fp, "%d,%llu\n", i, (unsigned long long)tempiSorgentiSeq[i]);
    }

    fclose(fp);
}



int main() {

    srand(time(NULL));

    Next_t *stato = (Next_t*) malloc(sizeof(Next_t));

    if (stato == NULL) {
        printf("Errore malloc stato\n");
        return 1;
    }

    int sorgenti[] = {0};
    int numSorgenti = 1;

    initNext(stato, sorgenti, numSorgenti);

    printf("Sorgenti iniziali: ");
    for (int i = 0; i < numSorgenti; i++) {
        printf("%d ", sorgenti[i]);
    }
    printf("\n\n");

    while (1) {

        NextResult result = next(stato);

        if (result.isEnd == 1) {
            break;
        }
    }

    salvaTempiSeq("tempi_seq.csv");

    free(stato);

    return 0;
}