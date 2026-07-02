#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "config.h"
#include "nextParDefinitivo.cu"




int main() {

    srand(time(NULL));

    Next_t *stato = (Next_t*) malloc(sizeof(Next_t));

    if (stato == NULL) {
        printf("Errore malloc stato\n");
        return 1;
    }

    int sorgenti[] = {0}; // parto dal nodo 0 come sorgente inziale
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
    
    salvaTempiPar("tempi_par_Definitivo.csv");
    free(stato);

    return 0;
}