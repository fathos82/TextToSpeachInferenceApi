---

# 1. Qualidade de Código

### TODO

Aplicar práticas de **Clean Code**.

---

### TODO

Adicionar **type annotations**.

---


### TODO

Tornar configuráveis os **pesos do cálculo de prioridade**.

**Parâmetros:**

* tempo ocioso do modelo
* prioridade da requisição

---

# 3. Suporte a CPU

### TODO

Adicionar suporte para execução em **ambiente sem GPU**.

---


---

# 4. Documentação

### TODO

Documentar arquitetura do sistema.

---

### TODO

Preparar publicação do projeto.

---

# Itens Concluídos

## Concorrência e Gerenciamento de Execução

### TODO (X)

Definir estratégia para **não descarregar modelos que estão em uso**.

---

### TODO (X)

Definir comportamento quando não existem modelos disponíveis para Invict.

**Possíveis soluções:**

* Caso não existam modelos livres:

  * Aguardar um modelo `running` finalizar.
  * Retornar erro informando indisponibilidade temporária.
* Avaliar estratégia onde a requisição **aguarda desde o início** até que um modelo esteja disponível.

---

## Correções Críticas

### TODO (X)

Corrigir problema onde **requisições GET assumem prioridade sobre carregamentos**, causando bloqueio da thread principal.

---

### TODO (Prioridade Alta) (X)

Corrigir problema onde **requisições GET assumem prioridade sobre carregamentos**, causando bloqueio da thread principal.

**Possíveis soluções:**

* Retornar erro informando que o modelo **está em processo de carregamento**.
* Implementar **carregamento assíncrono de modelos**.
* Separar threads de:

  * carregamento de modelo
  * execução de inferência.

**Consideração Importante**:

* Implementar carregamento assíncrono não significa que mais de um modelo não será carregado de uma vez, apenas que não vai afetar a thread principal, bloqueando apenas aquela que espera o carregamento do modelo.

---

## Controle de Capacidade da GPU Durante o Loading Inicial

### TODO (X)

Corrigir comportamento onde o sistema **carrega mais modelos do que a GPU suporta**, gerando eviction imediato.

**Possíveis soluções:**

* Carregar modelos **ordenados por prioridade**.
* Parar carregamentos assim que o limite de VRAM for atingido.
* Validar capacidade **antes de iniciar carregamento**.

---

## Infraestrutura e Arquitetura

### TODO (X)

Investigar por que **requisições não utilizam multithreading nativamente**.

---

## Configurabilidade

### TODO (X)

Tornar configurável o comportamento quando um **modelo é maior que a GPU**.

**Possíveis modos:**

* Encerrar API com erro.
* Emitir apenas warning e ignorar modelo.

---

## Métricas e Cálculo de Recursos

### TODO (X)

Implementar método **mais confiável para cálculo do tamanho real do modelo em memória**.

---

## CPU Offload During VRAM Eviction

### TODO (X)

Adicionar suporte a **CPU Offload durante eviction de modelos**.

Quando for necessário liberar VRAM para carregar um novo modelo, mover modelos da **GPU para CPU** em vez de descarregá-los completamente.

A funcionalidade deverá ser **configurável**.

**Config sugerida:** `enable_cpu_offload_eviction`

**Fluxo**

DISK → GPU
GPU → CPU (eviction por pressão de VRAM)
CPU → GPU (modelo requisitado novamente)
CPU → DISK (caso RAM precise ser liberada)

**Estados do modelo**

* `GPU_ACTIVE`
* `CPU_STANDBY`
* `DISK`

**Objetivos**

* Liberar VRAM mantendo o modelo em RAM.
* Evitar reload do disco quando o modelo for requisitado novamente.

---

### TODO

Implementar **tratamento estruturado de erros**.

---

# Configurabilidade

### TODO

Centralizar todas as configurações do scheduler e VRAM manager.

---

### TODO

Tornar configurável a exibição de **warnings e erros na resposta JSON**.

---
### TODO

Tornar configurável a **transferência de modelos para CPU** em momentos estratégicos.

**Possíveis soluções:**

* mover modelo para CPU quando ficar ocioso
* mover novamente para GPU quando requisitado.
