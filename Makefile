# ============================================================
# Compilatori e opzioni
# ============================================================

CC      := gcc
NVCC    := nvcc

CFLAGS  := -O2 -Wall -Wextra -std=c11
NVFLAGS := -O2 -std=c++14

# Cartella degli eseguibili
BIN_DIR := bin


# ============================================================
# Nomi degli eseguibili
# ============================================================

SEQ_BIN         := $(BIN_DIR)/sequenziale
CUDA_BASE_BIN   := $(BIN_DIR)/cuda_base
CUDA_UPDATE_BIN := $(BIN_DIR)/cuda_update
CUDA_DEF_BIN    := $(BIN_DIR)/cuda_definitivo


# ============================================================
# Target principale
# ============================================================

.PHONY: all
all: seq base update definitivo


# ============================================================
# Versione sequenziale
# Il main è già contenuto in nextSeq.c
# ============================================================

.PHONY: seq
seq: $(SEQ_BIN)

$(SEQ_BIN): nextSeq.c config.h | $(BIN_DIR)
	$(CC) $(CFLAGS) nextSeq.c -o $(SEQ_BIN)


# ============================================================
# Versione CUDA base
# mainparallel.cu include già nextPar.cu
# ============================================================

.PHONY: base
base: $(CUDA_BASE_BIN)

$(CUDA_BASE_BIN): mainparallel.cu nextPar.cu config.h | $(BIN_DIR)
	$(NVCC) $(NVFLAGS) mainparallel.cu -o $(CUDA_BASE_BIN)


# ============================================================
# Versione CUDA Update
# mainparallelUpdate.cu include già nextParUpdate.cu
# ============================================================

.PHONY: update
update: $(CUDA_UPDATE_BIN)

$(CUDA_UPDATE_BIN): mainparallelUpdate.cu nextParUpdate.cu config.h | $(BIN_DIR)
	$(NVCC) $(NVFLAGS) mainparallelUpdate.cu -o $(CUDA_UPDATE_BIN)


# ============================================================
# Versione CUDA definitiva
# mainparallelDefinitivo.cu include già nextParDefinitivo.cu
# ============================================================

.PHONY: definitivo
definitivo: $(CUDA_DEF_BIN)

$(CUDA_DEF_BIN): mainparallelDefinitivo.cu nextParDefinitivo.cu config.h | $(BIN_DIR)
	$(NVCC) $(NVFLAGS) mainparallelDefinitivo.cu -o $(CUDA_DEF_BIN)


# ============================================================
# Creazione cartella bin
# ============================================================

$(BIN_DIR):
	mkdir -p $(BIN_DIR)


# ============================================================
# Compilazione ed esecuzione
# ============================================================

.PHONY: run-seq
run-seq: seq
	./$(SEQ_BIN)

.PHONY: run-base
run-base: base
	./$(CUDA_BASE_BIN)

.PHONY: run-update
run-update: update
	./$(CUDA_UPDATE_BIN)

.PHONY: run-definitivo
run-definitivo: definitivo
	./$(CUDA_DEF_BIN)


# ============================================================
# Pulizia
# ============================================================

.PHONY: clean
clean:
	rm -rf $(BIN_DIR)


# ============================================================
# Ricompilazione completa
# ============================================================

.PHONY: rebuild
rebuild: clean all