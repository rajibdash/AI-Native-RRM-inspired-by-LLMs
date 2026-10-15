# AI-Native-RRM-inspired-by-LLMs

## Design flow

```mermaid
flowchart LR

subgraph IN[1. Network Inputs]
direction TB
IC[Initial Configuration
CSI-RS ports and FDD/TDD]
EI[External Inputs
DL buffer, power headroom, channel state]
ST[Scheduler State and recent decisions]
end

subgraph CTX[2. Context Assembly]
direction TB
MERGE[Combine constant IC with latest EI and state]
MSL[Apply sliding context window
Maximum Sequence Length, e.g. 1000 tokens]
end

subgraph PRE[3. Preprocessing Block 102]
direction TB
RULES[Rule-based mapping and signal normalization]
BREAK{Select tokenization method}
NAIVE[Naive
signal name plus value]
OFFSET[Offset-based
slot offset]
INTEGER[Integer
two-digit chunks]
FLOAT[Float
sign and digit groups]
MAP[Mapper 202
tokens to vocabulary IDs]
end

subgraph AGENT[4. AI Agent 104]
direction TB
ROUTE[Route token context by scheduling task]
subgraph TASKS[Transformer functional blocks 300a-d]
direction LR
PDCCH[PDCCH control scheduling]
PDSCH[PDSCH downlink data scheduling]
PUSCH[PUSCH uplink data scheduling]
PUCCH[PUCCH uplink control scheduling]
end
subgraph PDCCHFLOW[PDCCH autoregressive subtasks]
direction LR
USER[Predict user priority] -- selected UE --> NCCE[Predict number of CCEs]
NCCE -- UE and nCCE --> START[Predict starting CCE]
end
end

subgraph OUT[5. Decision Generation and Execution]
direction TB
DECODE[Postprocessing Block 106
decode output tokens and validate constraints]
DECISION[Compose RRM allocation decision]
APPLY[Apply allocation at current TTI]
UPDATE[Update buffers, power, channel and scheduler state]
end

IC -- static context --> MERGE
EI -- real-time signals --> MERGE
ST -- history --> MERGE
MERGE -- ordered signal sequence --> MSL
MSL -- bounded context --> RULES
RULES -- typed signals --> BREAK
BREAK -- categorical and bounded values --> NAIVE
BREAK -- slot-related values --> OFFSET
BREAK -- large-range integers --> INTEGER
BREAK -- floating-point values --> FLOAT
NAIVE -- tokens --> MAP
OFFSET -- tokens --> MAP
INTEGER -- tokens --> MAP
FLOAT -- tokens --> MAP
MAP -- token IDs --> ROUTE
ROUTE -- control task --> PDCCH
ROUTE -- downlink data task --> PDSCH
ROUTE -- uplink data task --> PUSCH
ROUTE -- uplink control task --> PUCCH
PDCCH -- context --> USER
START -- output tokens --> DECODE
PDSCH -- allocation tokens --> DECODE
PUSCH -- allocation tokens --> DECODE
PUCCH -- allocation tokens --> DECODE
DECODE -- actionable parameters --> DECISION
DECISION -- scheduled resources --> APPLY
APPLY -- observed outcome --> UPDATE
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

---

## Claimed Core
The claimed scheduler combines a preprocessing block that tokenizes radio-network signals with an AI agent that uses one or more Transformers to generate RRM decisions. Dependent claims cover IC and EI signal categories, breaker and mapper functions, the disclosed tokenization methods, task-specific functional blocks, and the four main scheduling channels.
