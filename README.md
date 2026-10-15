# AI-Native RRM inspired by LLMs (Draft)
This Markdown ready brief summarizes an AI-native scheduler that uses Transformer models to generate radio resource management decisions from tokenized network signals.


## Purpose and Scope
* Replace multiple isolated, heuristic RRM scheduling algorithms with a unified AI agent.
* Use the auto-regressive behaviour of Transformers to make sequential, context-aware resource-allocation decisions.
* Support PDCCH, PDSCH, PUSCH, and PUCCH scheduling tasks and their subtasks.
* Reduce feature engineering, input filtering, grouping, and platform-specific implementation effort.

## System Architecture
*	Input signals: Initial Configuration signals include CSI-RS port count and FDD/TDD mode. External Input signals include dynamic information such as downlink buffer status and power headroom.
*	Sequence window: Constant IC signals are combined with the most recent EI signals up to a maximum sequence length; an example MSL is 1000 tokens.
*	Preprocessing: Rule-based mapping, state handling, a breaker, and a token-to-ID mapper convert heterogeneous scheduler signals into model-ready tokens.
*	AI agent: Functional blocks contain one or more encoder-decoder Transformer models for the four scheduler task families.
*	Postprocessing: Model tokens are converted back into actionable scheduler outputs.
*	Execution: Predictions are generated at each transmission time interval when the scheduler makes a decision.

## Tokenization Strategy
* Naive tokenization: Prefix a signal value with its signal name and use the result as a token.
* Offset-based tokenization: Represent slot-related values as offsets from the current slot to reduce dictionary size.
* Integer tokenization: Split external-input integers into two-digit tokens from the least significant digits; output integers may remain single tokens.
* Floating-point tokenization: Use five tokens: sign, digits before the decimal, and three two-digit groups after the decimal, retaining up to six decimal places.
* Mapping: Convert each token to an identifier before it enters the AI agent.
  
## Scheduling Tasks and Outputs
* PDCCH: Downlink control scheduling, including user priority, number of CCEs, and starting CCE.
* PDSCH: Downlink user-data allocation from the base station to UEs.
* PUSCH: Uplink user-data allocation from UEs to the base station.
* PUCCH: Uplink control allocation for HARQ acknowledgements, scheduling requests, and channel-quality indicators.

## Training and Evaluation
*	Example data: 120,000 training samples plus 15,000 validation and 15,000 test samples from a simulated 1 km cell.
*	Example configuration: batch size 16, learning rate 1e-6, Adam optimizer, and approximately 50 epochs; multi-step cases may use about 90 epochs.
*	User-priority prediction accuracy: 94.8%.
*	Number-of-CCEs prediction accuracy: 96.25%.
*	Starting-CCE prediction accuracy: 87.45%.
*	Resampling, multi-step training, and multiple initializations can improve difficult predictions.

## Design flow

Read the pipeline from top to bottom: network inputs → context assembly → preprocessing → AI task routing → decision generation and execution. The nested PDCCH section expands its autoregressive scheduling steps; dashed arrows feed updated signals and history into the next transmission time interval (TTI).

```mermaid
flowchart TB

subgraph IN[1. Network inputs]
direction TB
IC[Initial configuration<br/>CSI-RS ports, FDD/TDD]
EI[External inputs<br/>DL buffer, power headroom,<br/>channel state]
ST[Scheduler state<br/>Recent decisions]
end

subgraph CTX[2. Context assembly]
direction TB
MERGE[Merge configuration,<br/>live signals and state]
MSL[Sliding context window<br/>Bounded token length]
end

subgraph PRE[3. Preprocessing block 102]
direction TB
RULES[Map and normalize signals]
BREAK{Choose tokenization}
NAIVE[Naive<br/>Name + value]
OFFSET[Offset-based<br/>Slot offset]
INTEGER[Integer<br/>Two-digit chunks]
FLOAT[Float<br/>Sign + digit groups]
MAP[Mapper 202<br/>Tokens to vocabulary IDs]
end

subgraph AGENT[4. AI agent 104]
direction TB
ROUTE[Route by scheduling task]
subgraph TASKS[Transformer functional blocks 300a-d]
direction TB
PDCCH[PDCCH<br/>Control scheduling]
PDSCH[PDSCH<br/>Downlink data]
PUSCH[PUSCH<br/>Uplink data]
PUCCH[PUCCH<br/>Uplink control]
end
subgraph PDCCHFLOW[PDCCH autoregressive subtasks]
direction TB
USER[Predict user priority] -- selected UE --> NCCE[Predict number of CCEs]
NCCE -- UE and nCCE --> START[Predict starting CCE]
end
end

subgraph OUT[5. Decision generation and execution]
direction TB
DECODE[Postprocessing block 106<br/>Decode tokens, validate constraints]
DECISION[Compose RRM decision]
APPLY[Apply allocation<br/>Current TTI]
UPDATE[Update signals<br/>and scheduler state]
end

IC --> MERGE
EI --> MERGE
ST --> MERGE
MERGE --> MSL --> RULES --> BREAK
BREAK -- categorical / bounded --> NAIVE
BREAK -- slot --> OFFSET
BREAK -- integer --> INTEGER
BREAK -- float --> FLOAT
NAIVE --> MAP
OFFSET --> MAP
INTEGER --> MAP
FLOAT --> MAP
MAP --> ROUTE
ROUTE --> PDCCH
ROUTE --> PDSCH
ROUTE --> PUSCH
ROUTE --> PUCCH
PDCCH --> USER
START --> DECODE
PDSCH --> DECODE
PUSCH --> DECODE
PUCCH --> DECODE
DECODE --> DECISION --> APPLY --> UPDATE
UPDATE -. next TTI .-> EI
UPDATE -. refreshed history .-> ST

classDef input fill:#E8F1FB,stroke:#2F75B5,color:#17365D;
classDef process fill:#E2F0D9,stroke:#70AD47,color:#274E13;
classDef model fill:#FFF2CC,stroke:#BF9000,color:#7F6000;
classDef output fill:#FCE4D6,stroke:#C65911,color:#843C0C;
class IC,EI,ST input;
class MERGE,MSL,RULES,BREAK,NAIVE,OFFSET,INTEGER,FLOAT,MAP process;
class ROUTE,PDCCH,PDSCH,PUSCH,PUCCH,USER,NCCE,START model;
class DECODE,DECISION,APPLY,UPDATE output;

```

Context assembly orders the initial configuration, latest external inputs and scheduler history into a sliding window bounded by the maximum sequence length (for example, 1000 tokens). Preprocessing uses rule-based mapping and normalization, then tokenizes categorical or bounded values, slot offsets, large-range integers or floating-point values before mapping tokens to vocabulary IDs. After execution, buffers, power, channel information and scheduler state are refreshed for the next TTI.

---

## Claimed Core
The claimed scheduler combines a preprocessing block that tokenizes radio-network signals with an AI agent that uses one or more Transformers to generate RRM decisions. Dependent claims cover IC and EI signal categories, breaker and mapper functions, the disclosed tokenization methods, task-specific functional blocks, and the four main scheduling channels.

## Disclaimer
Some description needs to be refined based on understanding maturity level. All opinions are own classified and generated via AI, so responses might have mistakes.


