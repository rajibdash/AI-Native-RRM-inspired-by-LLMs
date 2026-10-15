# AI-Native RRM inspired by LLMs (Draft)
This document explains the design in the repository's [17-page source PDF](../AI-Native%20RRM%20inspired%20by%20LLMs.pdf), *AI - Native radio resource management inspired by large language models (LLMs)*. References such as §[0057] refer to the PDF's numbered paragraphs, not this Markdown's sections.

> **Draft/research concept, not a production scheduler or a fully standards-compliant implementation.** The diagrams reconstruct the written disclosure; they are not reproductions of the referenced figures. The PDF contains figure descriptions and table headings, but not the actual figure graphics or table data. Its reported example results are unverified here, not results of this repository.

The earlier Markdown summary is retained and expanded below. Its PRACH, separate UL/DL agent, and security notes are distinguished from the PDF. For the runnable implementation, see [architecture](architecture.md) and [extension guidance](extending.md).

- [Detailed design flow](#design-flow)
- [Signal and tokenization legend](#signal-and-tokenization-legend)
- [PDCCH autoregressive detail](#pdcch-autoregressive-detail)
- [Training and evaluation](#training-and-evaluation-simulation-environment-and-results)
- [Source coverage and limitations](#source-coverage-and-limitations)
- [Relationship to the research prototype](#relationship-to-the-research-prototype)

## Background
* AI is expected to play a crucial/pivotal role in next generation wireless systems, i.e., 6G, by either enhancing or replacing current technologies used in 4G and 5G systems. This is caused by the need for more efficient and adaptive solutions to manage complex communication environments. For instance, AI is shown to improve radio resource allocation, better energy efficiency, spectrum sensing, and latency in various scenarios. (__NOTE__: Proactive Security and threat prediction is also **IMPORTANT**)
  
* Radio Resource Management (RRM) and its scheduling mechanisms are a significant area of impact for Al. This is because RRM includes various multi-objective optimization problems and classification tasks which, unlike traditional approaches, Al is able to address efficiently. For instance, recent studies show Al’s potential to _*improve resource allocation while adapting to various dynamic conditions i.e., RF conditions*_.
  
* The known prior art presents a transformer-based deep reinforcement learning (TDRL) approach that optimizes resource allocation in multi-user cellular networks, improving spectral efficiency and fairness. Likewise, the decision transformer framework enhances adaptability and efficiency in resource management. In addition, the prior art proposes a deep reinforcement learning (DRL) model for load balancing in 6G networks, which improves throughput and latency by adapting to real time network conditions and sudden traffic changes. Such models based on __reinforcement learning techniques__ often rely on user-defined reward functions that could be potentially far from the real-world requirements needed by the operators.
  
* The prior art demonstrates the use of Transformers in Massive MIMO processing and __semantic communication__, improving both physical layer and higher- level communication in 6G networks. __Transformer__ models are also applied in channel state information (CSI) prediction for V2X communication, enhancing interference management through accurate CSI predictions. Other prior art explore transformer based methods for optimizing resource allocation in multicarrier NOMA systems, focusing on channel assignment and power allocation. Finally, the SURE model as used in the prior art uses Transformers for uplink radio resource prediction in 5G dual connectivity, improving throughput through joint 4G and 5G training.
  
* While the above described methods provide insights into various aspects of RRM and transformers, most of them do not specifically address the challenges associated with scheduling tasks, which are essential for resource management optimization in multi-user environments or even practical implementation strategies in dynamic real-world scenarios.
  
* As previously mentioned, RRM includes various multi-objective optimization problems and classification tasks. Many of such problems either don’t have an optimal solution or their optimal solution is extremely complex to implement. Hence, various suboptimal or heuristic algorithms are used which achieve subpar performance. Additionally, a lot of input grouping, filtering and preprocessing are required to address various tasks within RRM, e.g., in scheduling, which increases the latency of decision making or packet processing.

## Purpose and Scope
* Replace multiple isolated, heuristic RRM scheduling algorithms with a __unified AI agent__ that allocates resources in a more efficient, adaptive and context-aware manner. 
* Use the auto-regressive behaviour of Transformers to make sequential, context-aware resource-allocation decisions.
* Support PDCCH, PDSCH, PUSCH, and PUCCH scheduling tasks and their subtasks. The earlier Markdown also proposes PRACH for initial access; this is not specified in the PDF's four-task design.
* Reduce feature engineering, input filtering, grouping, and platform specific implementation effort.
* The earlier Markdown proposes decoupled uplink/downlink agents to explore uplink throughput and capacity. This is a conceptual extension, not a PDF result or implemented feature.

## System Architecture
*	Input signals: Initial Configuration signals include CSI-RS port count and FDD/TDD mode. External Input signals include dynamic information such as downlink buffer status and power headroom.
*	Sequence window: Constant IC signals are combined with the most recent EI signals up to a maximum sequence length, an example MSL is 1000 tokens.
*	Preprocessing: Scheduler 100 contains preprocessing 102 (rule-based mapping 108, tokenizer 110, States 112), AI agent 104, and postprocessing 106. Tokenizer 110 contains breaker 200 and mapper 202.
*	AI agent: Functional blocks contain one or more encoder-decoder Transformer models for the four scheduler task families.
*	Postprocessing: Model tokens are converted back into actionable scheduler outputs.
*	Execution: Predictions are generated at each transmission time interval when the scheduler makes a decision.

## Tokenization Strategy
* Naive tokenization: Prefix a signal value with its signal name and use the result as a token.
* Offset-based tokenization: Represent slot-related values as offsets from the current slot to reduce dictionary size.
* Integer tokenization: Split external-input integers into two-digit tokens from the least significant digits; output integers remain single tokens.
* Floating-point tokenization: Use five tokens: sign, digits before the decimal, and three two-digit groups after the decimal; ignore digits beyond six decimal places.
* Mapping: Convert each token to an identifier before it enters the AI agent.
  
## Scheduling Tasks and Outputs
* PDCCH: Downlink control scheduling, including user priority, number of CCEs, and starting CCE.
* PDSCH: Downlink user-data allocation from the base station to UEs.
* PUSCH: Uplink user-data allocation from UEs to the base station.
* PUCCH: Uplink control allocation for HARQ acknowledgements, scheduling requests, and channel-quality indicators.
* PRACH: Initial access and link budget, proposed only in the earlier Markdown; not an implemented or learned task.

## Design flow

Read top to bottom. Solid arrows show the conceptual prediction path. Dashed arrows show training, sequential conditioning, and the next-TTI feedback interpretation. The written source identifies States 112 but does not specify its internal schema or wiring; showing scheduler history and applied outcomes is an explanatory interpretation consistent with the prototype, not a recovered missing figure. Task routing is a logical view of the functional blocks, not a specified routing algorithm.

```mermaid
flowchart TB
    IC["Initial configuration - IC<br/>DL CSI-RS port count; FDD or TDD<br/>Constant during simulation"]
    EI["External inputs - EI<br/>User DL buffer; power headroom<br/>New signals arrive continuously"]

    subgraph SCHED["Scheduler 100"]
        subgraph PRE["Preprocessing 102"]
            STATE["States 112<br/>Scheduler state/history interpretation"]
            CTX["Assemble bounded sliding context<br/>Constant IC + most recent EI<br/>Maximum sequence length - MSL<br/>Example: 1000 tokens"]
            RULES["Rule-based mapping 108<br/>Mapping rules not specified"]
            subgraph TOK["Tokenizer 110"]
                BREAK{"Breaker 200<br/>Select method per signal"}
                NAIVE["Naive<br/>Signal name + value"]
                OFFSET["Slot-related signals<br/>Offset from current slot"]
                INTEGER["Large-range EI integers<br/>Two-digit chunks<br/>Least significant first"]
                FLOAT["Floating point<br/>Sign + pre-decimal digits<br/>+ three two-digit fractional groups<br/>Ignore digits beyond six places"]
                MAP["Mapper 202<br/>Each token to an identifier"]
            end
        end

        subgraph AGENT["AI agent 104 - mimics a rule-based scheduler"]
            ROUTE["Logical task routing<br/>Functional blocks 300a-d<br/>Each has one or more encoder-decoder Transformers 302a-n"]
            PDCCH["PDCCH<br/>Downlink control scheduling"]
            PDSCH["PDSCH<br/>Downlink user data"]
            PUSCH["PUSCH<br/>Uplink user data"]
            PUCCH["PUCCH<br/>HARQ ACKs; scheduling requests; CQI"]
            USER["User priority<br/>Output: user ID"]
            NCCE["Number of CCEs<br/>Output: nCCE and user ID"]
            START["Starting CCE<br/>Output: startCCE and user ID"]
        end

        POST["Postprocessing 106<br/>Reverse preprocessing<br/>IDs to tokens to output signals"]
        DECISION["RRM decision for current TTI"]
    end

    APPLY["Execute scheduling decision"]
    UPDATE["Next TTI<br/>Refresh external inputs and applied state"]
    TRAIN["Offline simulation and teacher outputs<br/>Tokenize IC, EI, and output signals<br/>Train / validate / test Transformer models"]

    IC --> CTX
    EI --> CTX
    STATE -. state context interpretation .-> CTX
    CTX --> RULES --> BREAK
    BREAK --> NAIVE --> MAP
    BREAK --> OFFSET --> MAP
    BREAK --> INTEGER --> MAP
    BREAK --> FLOAT --> MAP
    MAP --> ROUTE
    ROUTE --> PDCCH --> USER
    USER --> NCCE --> START --> POST
    USER -. prior user choice .-> START
    ROUTE --> PDSCH --> POST
    ROUTE --> PUSCH --> POST
    ROUTE --> PUCCH --> POST
    POST --> DECISION --> APPLY --> UPDATE
    UPDATE -. latest EI .-> EI
    UPDATE -. applied outcomes interpretation .-> STATE
    TRAIN -. learned parameters, not a per-TTI training step .-> ROUTE
```

Context assembly is drawn before tokenization for readability, but **MSL bounds model-input tokens**, not a count of raw signals. Constant IC is retained while older EI is displaced by recent EI for each prediction (§[0057]). The PDF does not define overflow behavior, signal boundaries, normalization rules, or the States block's update policy. Those must not be inferred as validated design details.

The task blocks represent families of scheduling decisions; the PDF gives no internal subtask sequence for PDSCH, PUSCH, or PUCCH. It does not prescribe an execution order among the four families. Postprocessing reverses preprocessing (§[0058]); constraint validation and fallback are prototype safeguards, not specified PDF blocks. Predictions occur at each TTI when the scheduler makes a scheduling decision; the feedback arrows explain this repeated operation, not online retraining.

### Compact architecture map

```mermaid
flowchart LR
    INPUT["Network IC / EI / state"] --> PRE["Preprocessing 102<br/>Bounded context; mapping; tokens to IDs"]
    PRE --> AI["AI agent 104<br/>Task blocks; encoder-decoder Transformers"]
    AI --> POST["Postprocessing 106<br/>Reverse signal representation"]
    POST --> EXEC["Execute RRM decision"]
    EXEC -. next TTI inputs and state .-> INPUT
```

## Signal and tokenization legend

The following preserves the signal representation details in §[0056]–[0066]. IC, EI, **and output signals** are tokenized for training/prediction; values can be integer, Boolean, or floating point. Unlike ordinary word tokenization, different signal types need different methods. Even different methods for the same type may change model performance.

| Node / method | Source detail and purpose |
| --- | --- |
| IC | Number of downlink channel-state-information reference-signal (CSI-RS) ports and FDD/TDD selection; constant during the simulation. |
| EI | Dynamic user downlink buffer status and power headroom. Not all past EI can be fed to the model because memory/token counts would grow without bound. |
| States 112 / mapping 108 | Named preprocessing components; their internals are not described. Recent decisions in the diagram are an explanatory state interpretation. |
| Context / MSL | For every prediction, constant IC followed by the most recent EI up to the limit; 1000 is an example, not a universal requirement or the prototype default. |
| Naive | Prefix a signal's value with its name; used for many EI and output signals. Large value ranges can cause **dictionary size explosion (DSE)**. Boolean values fit the heterogeneous signal scheme, but the PDF gives no separate Boolean algorithm. |
| Offset | For slot-related signals such as `PUCCHSlot`, use the offset from the current slot instead of an absolute slot value. Intended to reduce dictionary size and prediction difficulty. |
| Integer | Large-range EI such as `nrofbits`, `size`, and `nrofucibits` are split into two-digit chunks, least significant first. Output integers remain single tokens for efficiency. |
| Floating point | Exactly five conceptual tokens: sign, digits before the decimal point, then three two-digit fractional groups. Ignore digits after the sixth decimal place; the PDF does **not** specify rounding. |
| Breaker 200 / mapper 202 | The breaker partitions signals using one or more of these methods; the mapper assigns each resulting token an ID before model input. No concrete vocabulary inventory or special-token grammar is supplied. |
| Postprocessing 106 | Reverse preprocessing to recover scheduler output signals. This is not evidence of standards-compliant execution or a validation/fallback algorithm. |

For illustration only (not literal source tokens): integer `123456` has chunks `56`, `34`, `12`; float `-12.3456789` has conceptual pieces `-`, `12`, `34`, `56`, `78`. The source does not define delimiters, leading-zero handling, padding, or out-of-range handling.

## PDCCH autoregressive detail

PDCCH carries downlink control, including scheduling commands allocating other downlink resources. Its user selection and Control Channel Element (CCE, a group of resources) allocation are sequential (§[0052]–[0057], [0071]–[0079]):

```mermaid
flowchart LR
    CONTEXT["Current bounded IC / EI context"] --> USER["1. User priority<br/>Which user is scheduled next?<br/>Output: user ID"]
    USER --> NCCE["2. CCE count<br/>How many CCEs, and for whom?<br/>Output: nCCE + user ID"]
    NCCE --> START["3. Starting CCE<br/>Where does the user's PDCCH begin?<br/>Output: startCCE + user ID"]
    CONTEXT -. contextual information .-> NCCE
    CONTEXT -. contextual information .-> START
    START --> OUT["Postprocess and execute"]
```

The arrows express the design's sequential dependency, **not proof that all reported experiments used one end-to-end model**. The PDF describes per-subtask Transformer models; for nCCE it specifically proposes a two-step improvement: predict user ID with high accuracy, then condition a second model on that prediction (§[0076]). It does not specify a complete inter-model interface, token ordering for each output pair, or a per-UE iteration/termination rule. A complete priority list or multi-user allocation loop must not be invented.

## Training and Evaluation (Simulation environment and results)

These are **example settings and results reported by the PDF**, not reproduced experiments, recommended production parameters, or measurements of the Python prototype.

| Item | Visible source detail |
| --- | --- |
| Data (§[0067]) | Example 120,000 training examples, 15,000 validation, 15,000 test; simulated **1 km radius** cell with **two high-speed users** to vary channel conditions and expose diverse input/output tokens. The earlier Markdown's 130,000/16,000/16,000 figures do not match the PDF. |
| Training (§[0068]) | Small batch size, e.g. 16; low learning rate, e.g. `1e-6`; Adam; about 50 epochs, or about 90 for some multi-step predictions. Resampling is proposed to mitigate data bias. |
| Evaluation (§[0070]) | Accuracy and multi-class precision/recall. A prediction is correct when the generated token matches the scheduler token. Skipped/repeated tokens are mispredictions; confusion matrices investigate errors and bias. |
| User priority (§[0071]) | **Three-user** scenario (distinct from the two-user training example); reported accuracy **94.8%**. Training/validation losses are described as decreasing with steps/epochs (FIGS. 4–5). |
| nCCE (§[0072]–[0076]) | Predict nCCE and user ID; reported accuracy **96.25%**. Training/validation losses referenced in FIGS. 6–7. |
| nCCE error analysis | FIG. 8 is described as having a strong diagonal (high recall), small off-diagonal entries, rare repeated tokens in the first row, no confusion between user-priority and nCCE token types in the next two rows, and a slight bias toward one CCE. `ncce4` has poorer precision/recall because of fewer training examples. |
| Conditional nCCE metrics | Tables 2–3 are described as showing improved average precision/recall when user ID is correct, motivating the two-step approach above. Their numeric cells are absent. |
| Attention (§[0076]) | FIG. 9 uses input-token indices on the x-axis. Attention is described as mainly on recent/rightmost tokens but also middle-context information, preventing the proposed MSL reduction. Power-related tokens receive significant attention along with non-power signals. This is a reported qualitative observation, not a new attention analysis. |
| startCCE (§[0079]) | Predict user ID and starting CCE; reported accuracy **87.45%**. Multi-step training, resampling, and multiple initializations are described as improving performance. Losses are referenced in FIGS. 10–11; Tables 4–5 describe higher average precision/recall when user ID is correct. |

Table 1 is headed “Training Parameters,” but no table body is visible. Tables 2–5 likewise have headings and narrative descriptions only. No missing hyperparameters, precision/recall values, curve coordinates, confidence intervals, or implementation details are reconstructed here.

## Source coverage and limitations

### Provenance, motivation, and claims

- Abstract and §[0001]–[0002]: scheduler preprocessing produces tokens and one or more Transformers produce RRM decisions. The disclosure cites US provisional application **63/713653**, filed **October 30, 2024**; this is source provenance, not a repository claim of ownership or legal status.
- §[0003]–[0008], [0052]–[0055]: motivation covers 6G, efficiency, energy, spectrum sensing and latency; multi-objective/classification RRM problems; difficult optimal solutions and suboptimal heuristics; and grouping/filtering/preprocessing overhead. Prior work includes transformer DRL and decision transformers for resource allocation, spectral efficiency/fairness and load balancing, Massive MIMO/semantic communication, V2X CSI prediction/interference management, multicarrier NOMA channel/power allocation, and SURE uplink prediction with joint 4G/5G training. User-defined RL rewards may not match operator requirements.
- §[0009]–[0018]: aim to replace all or most isolated algorithms with a context-aware, autoregressive agent mimicking a rule-based scheduler. Claimed advantages include constant running time/memory, easier fine-tuning, commodity matrix-multiplication accelerators, lower cloud-RAN porting cost (proprietary hardware to platforms such as x86), and potentially less feature engineering/filtering/grouping and latency. **These are conceptual advantages, not validated timing, memory, or throughput guarantees.** Representation mapping remains part of preprocessing.
- §[0019]–[0036]: drawing descriptions and embodiment framing. FIGS. 1–3 concern architecture/preprocessing/agent; FIGS. 4–11 concern PDCCH evaluation; FIGS. 12–16 concern deployment/device/virtualization examples. Their actual drawings are not present in the supplied PDF.
- Claims 1–6: (1) preprocessing plus Transformer AI scheduler; (2) IC/EI inputs; (3) breaker/mapper; (4) the four tokenization methods; (5) task-specific functional blocks with one or more Transformers; (6) PDCCH/PDSCH/PUCCH/PUSCH tasks. The “Claimed Core” below summarizes these, not an implementation compliance finding.

### Terminology and deployment embodiments

The remaining source material is deployment context, **not extra scheduler stages or implemented integrations**:

| Source | Details retained |
| --- | --- |
| §[0037]–[0045] | Abbreviation glossary and definitions: a radio node is an access node or wireless device; access nodes include gNB/eNB, macro/low-power/relay nodes; core nodes include MME/P-GW/SCEF; wireless devices include UE/MTC; network nodes can be RAN or core. A cell is a set of radio resources (antenna ports, time, frequency); concepts can also apply to beams. 3GPP TS 38.211 and TS 38.214 V15.1.0 (2018-03) are examples, with versions understood at filing time; concepts are not restricted to 3GPP. |
| §[0080]–[0094], FIG. 12 | Communication system 1200: telecom network 1202 with access network 1204, core 1206/core nodes 1208, access nodes 1210A/B, UEs 1212A–D, hub 1214, host 1216. Direct/indirect wired or wireless paths; host services include media, collection/analytics, remote control and surveillance. Core functions include MSC, MME, HSS, AMF, SMF, AUSF, SIDF, UDM, SEPP, NEF and UPF. |
| §[0082]–[0083] | Disaggregated/multivendor O-RAN examples: O-RU, O-DU, O-CU-CP/UP, near/non-real-time RIC with xApps/rApps; interfaces listed as A1, F1, W1, E1, E2, X2, Xn and open fronthaul user/management planes. Logical/virtual nodes and O-Cloud with SMO/O2 orchestration are possible embodiments, not integrations provided here. |
| §[0088]–[0094] | Multi-standard/multi-RAT networks: 2G–6G, GSM/UMTS/LTE/NR, WLAN/Wi-Fi, WiMAX, Bluetooth, Z-Wave, NFC, ZigBee, Li-Fi, LoRa/Sigfox. Network slicing examples URLLC, eMBB, mMTC/massive IoT; automated/event/request-driven UEs; MR-DC/EN-DC. Hub roles include router/controller, temporary data collection/analysis, media source, low-energy IoT proxy/orchestrator; persistent/intermittent or wired connections, M2M/direct UE paths, dedicated or non-dedicated hubs. |
| §[0095]–[0097], FIG. 13 | WLAN system 1300: APs 1310A–D, STAs 1312A–E, BSSs 1320A–D, data network 1330 and application service platform 1332. A→A, B/C→B, D→C, E→D are the described STA/AP groupings. AP selection depends on location/channel conditions; OFDM/contention access examples use 2.4/5/6/60 GHz. STAs include computers, phones, AR/VR, smart-home, printer, media and storage devices; links carry voice/media/data services. |
| §[0098]–[0112], FIG. 14 | Wireless device 1400 (UE/STA): processing 1402, bus 1404, I/O 1406, power 1408, memory 1410 with programs 1414/data 1416, communications 1412 with transmitter 1418/receiver 1420/antenna 1422. Hardware state machines, FPGA/ASIC, CPU/DSP, firmware/software, shared or repeated components are alternatives. I/O covers displays/audio/cameras/sensors/pointing devices/smartcards/actuators and USB; power can be battery, external, photovoltaic or power cell with conversion/charging. |
| §[0104]–[0107] | Memory alternatives include RAM/ROM/PROM/EPROM/EEPROM, magnetic/optical/removable/flash storage, RAID, USB, HD-DVD/Blu-ray/HDDS, DIMM/SDRAM and UICC (USIM/ISIM, embedded/integrated/removable). Communications span cellular/Wi-Fi/LPWAN, short range, location/GPS, voice/data/media; examples include CDMA/WCDMA/GSM/LTE/NR/UMTS, WiMAX, Ethernet/TCP-IP, SONET/ATM, QUIC/HTTP. |
| §[0099], [0108]–[0112] | D2D/sidelink, DSRC and V2V/V2I/V2X; devices need not have human users. Sensor reports may be periodic, random, triggered, requested or streaming, directly or relayed; actuators respond to received commands. IoT examples cover household appliances, lighting/meters, security/environment sensors, locks/doorbells, HVAC, vehicles/parking/charging, wearables, tracking, agriculture, industrial robots, UAVs and medical monitoring/robots. M2M/MTC/NB-IoT and vehicle status reporting are examples; a drone sensor/controller/actuator illustrates combined functions. |
| §[0113]–[0126], FIG. 15 | Network node 1500: processing 1502, memory 1504, communications 1506, power 1508, antenna/array 1510; RF 1512/baseband 1514, ports 1516, front end 1518, filters 1520/amplifiers 1522. SOC, integrated/separate chips/boards/radio/digital units, external antennas, shared/duplicated multi-RAT components and distributed/shared controllers are alternatives. Front ends condition/convert signals for transmit/receive; grid power/battery backup and administrative I/O are possible. |
| §[0113]–[0115] | Node examples include AP/BS/eNB/gNB/O-RAN, femto/pico/micro/macro, relay/donor, centralized/distributed units, RRU/RRH, antenna-integrated radio/DAS, multi-TRP/MSR, RNC/BSC/BTS, transmission points, MCE, O&M/OSS/SON and positioning/MDT nodes. These examples do not expand the prototype's task support. |
| §[0127]–[0132], FIG. 16 | Virtualization environment 1600: applications/network functions 1602 on hardware 1604, hypervisor/VMM layer 1606, VMs 1608A/B with virtual compute/memory/network/storage; management/orchestration 1610 handles lifecycle, optional control system 1612 links hardware/radio units. NFV can consolidate on standard servers/switches/storage in data centers or customer premises; hardware may be standalone or clustered, radios supply connectivity, non-radio nodes may be entirely virtual. O-Cloud/SMO/O2 is optional. |
| §[0133]–[0137] | Hardware/software/firmware partitioning and shared/distributed components are flexible. Functions may run from stored non-transitory instructions or hard-wired circuitry. Illustrated order is representative: operations can be reordered, combined or overlapped. No extra measured scheduler capability follows from these embodiments. |

Source inconsistencies are not silently resolved into new facts: §[0066] lists PDCCH twice and omits PDSCH; the four-family diagram follows §[0015], [0051]–[0052] and claim 6. The WLAN text has inconsistent STA identifiers, and §[0116] has a memory-number typo; the table uses the surrounding descriptions' consistent identifiers. The two-user data example and three-user priority example remain distinct. The source PDF remains the reference for its full glossary, wording, and ancillary device examples.

## Relationship to the research prototype

| PDF concept | Implemented research interpretation |
| --- | --- |
| One or more encoder-decoder models per functional block | One shared encoder-decoder Transformer with task markers and a fixed composed action grammar, not separately trained models for each PDF block. |
| Constant IC plus recent EI, example MSL 1000 | Default 256-token context retains configuration/live observation and fits recent whole applied-decision history records; raises an error if mandatory input cannot fit. |
| Name/value, offset, integer, five-piece float representations | Fixed deterministic vocabulary with field/task markers, offsets, signed least-significant-first integer chunks and explicit numeric delimiters. Floats **round half-up** to six decimals and may use multiple integer chunks; this is not the PDF's exact five-token/truncation scheme. |
| Sequential PDCCH user / nCCE / startCCE | Autoregressive UE → aggregation → CCE start fields in a single slot sequence; no full learned priority ranking. |
| Postprocessing and scheduling execution | Strict action parsing, whole-slot constraint validation and deterministic baseline fallback before synthetic execution. These safeguards extend the source concept. |
| Four task families | At most one grant per task per slot, with bounded UE/PRB/CCE/MCS/symbol ranges, simplified FDD/TDD direction and resource coupling. Not full NR CORESET/search-space/PHY behavior. |
| TTI operation | Seeded toy queue/channel simulator; applied decisions inform later context. No hard real-time guarantee, real-radio adapter, online training, or field validation. |
| Rule-based scheduler imitation and reported experiments | Synthetic deterministic teacher, held-out episode seeds and checkpointed local training; no reproduction of PDF training scale, accuracy, throughput, or optimality claims. |

See [architecture](architecture.md) for contracts and bounds and [extension guidance](extending.md) for PRACH or separate UL/DL agents. The earlier Markdown's proactive-security note is an aspiration, not an evaluated PDF mechanism or implemented threat predictor.

---

## Claimed Core
The claimed scheduler combines a preprocessing block that tokenizes radio-network signals with an AI agent that uses one or more Transformers to generate RRM decisions. Dependent claims cover IC and EI signal categories, breaker and mapper functions, the disclosed tokenization methods, task-specific functional blocks, and the four main scheduling channels.

## Disclaimer
Some description needs to be refined based on understanding maturity level. All opinions are own classified and generated via AI, so responses might have mistakes.

The source concept and this explanatory reconstruction remain research material. Missing figures/tables and unspecified interfaces are not evidence of working implementations, complete 3GPP compliance, or validated training results.
