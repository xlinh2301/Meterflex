# PACER-Net v2: Evidence-Based Architecture Specification

**Full name:** Pitch-Adaptive Spatial-Channel OCR Network v2  
**Short name:** PACER-Net v2 / PACER-SC  
**Status:** Draft for review  
**Date:** 2026-11-10  
**Task:** Variable-length numeric OCR for mechanical water-meter displays  
**Primary baselines:** PP-OCRv4 and PACER B4 calibrated control

> This document is a design proposal, not an experimental result. No PACER-Net v2 run is included in the claims below.

---

## 1. Executive summary

PACER-Net v2 is proposed as a **controlled replacement study** for two parts of the current recognition stack:

1. the late representation stages of the PPLCNetV3-based backbone; and
2. the feature-to-sequence neck based on SVTR-style processing.

The proposal does **not** claim that PPLCNetV3 or SVTR is universally defective. The claim is narrower:

> Their known efficiency and sequence-arrangement trade-offs may be mismatched with the geometry of mechanical water-meter digits: mostly horizontal character order, vertical wheel-transition evidence, variable crop width, repeated digits, and padded right-hand regions.

PACER-Net v2 therefore introduces two independently testable ideas:

- **Spatial-channel backbone block:** directional spatial mixing plus content-dependent channel interaction.
- **Pitch-Adaptive Rearrangement Neck (PARN):** vertical-aware feature rearrangement, horizontal sequence modeling, and pitch-conditioned local evidence before valid-width CTC decoding.

The design is intentionally conservative. The first screening round keeps early PPLCNetV3 stages, the numeric CTC head, the dictionary, preprocessing, valid-width masking, and evaluation protocol fixed. Only one architectural factor changes per experiment arm.

### Target

The target is to beat the PP-OCRv4 reference on both frozen headline splits:

| Metric | PP-OCRv4 reference | PACER-Net v2 target |
|---|---:|---:|
| In-domain test EM | 94.19% | greater than 94.19% |
| Cross-data EM | 83.41% | greater than 83.41% |

A validation improvement alone is not sufficient.

---

## 2. What is known, what is observed, and what is hypothesized

A central correction to the previous draft is to separate evidence levels.

| Evidence level | Meaning in this specification | Example |
|---|---|---|
| **Published** | Reported by an external paper or official OCR study | Lightweight OCR has accuracy-latency trade-offs when global sequence mixing is reduced |
| **Observed on WMD** | Measured in the current project | Valid-width masking reduced padding-related insertion errors; E2 had the strongest cross-data signal among the adapter arms |
| **Hypothesis** | A mechanism that is plausible but unproven on WMD | Directional late-backbone mixing will improve digit boundary and wheel-transition representation |
| **Design choice** | An implementation decision made to isolate a hypothesis | Keep early PPLCNetV3 stages and use zero-initialized residual adapters first |

Only published and WMD-observed evidence should be written as established facts. Hypotheses must be promoted by controlled experiments.

### 2.1. Review form and scope

This document uses a **narrative/integrative technical review**, not a systematic review. The purpose is architecture selection for the WMD experiment program, not an exhaustive estimate of every OCR paper.

**Scope:** lightweight OCR backbones, SVTR-family recognition necks, CTC feature arrangement, directional spatial mixing, channel interaction, and alignment for horizontally ordered numeric displays.

**Checked source families:**

- PP-OCRv3 and SVTR-LCNet, for the lightweight OCR accuracy/efficiency trade-off;
- SVTR, for the visual sequence-recognition formulation;
- SVTRv2, for CTC-oriented feature rearrangement;
- generic lightweight vision papers, only as mechanism references for spatial/channel block candidates.

**Selection rule:** use original papers or official project papers for mechanism claims; use WMD logs and result files for project claims; label reader-inferred WMD implications as hypotheses.

**Exclusions:** no claim of exhaustive database coverage, no claim that a paper's limitation automatically applies to WMD, and no citation is accepted solely from a search snippet.

### 2.2. Claim and evidence contract

Every architecture decision in this specification must be represented as:

| Field | Required content |
|---|---|
| `claim_id` | Stable identifier such as `CLM-BB-01` |
| `claim` | One testable statement |
| `source_or_run` | Paper identifier or WMD experiment identifier |
| `evidence_status` | `PUBLISHED`, `MEASURED`, `MIXED`, `DESIGNED`, or `NOT_RUN` |
| `locator` | Paper section/table or project file/metric key |
| `interpretation` | What the evidence supports, without extending it beyond scope |
| `residual_gap` | What remains unverified |

`PUBLISHED` means an external paper reports the mechanism or trade-off. `MEASURED` means the WMD project measured the behavior. `MIXED` means both exist but the WMD causal link is not isolated. `DESIGNED` means a control is specified but not behaviorally tested. `NOT_RUN` means the proposed experiment has not run.

`★ Insight ─────────────────────────────────────`
The architecture is not justified by a list of fashionable modules. It is justified by matching each proposed module to a specific failure mode, preserving a falsifiable control, and recording the remaining evidence gap.
`─────────────────────────────────────────────────`

---

## 3. Current baseline and the actual research gap

### 3.1. Reference results

| Model | Validation EM | In-domain test EM | Cross-data EM | Interpretation |
|---|---:|---:|---:|---|
| PP-OCRv4 reference | not used as headline | **94.19%** | **83.41%** | frozen external reference |
| PACER E0 calibrated control | 91.93% | 92.99% | 81.66% | current PACER control |
| PACER E1 Star adapter | 91.20% | 92.65% | 82.10% | extra nonlinear channel interaction |
| PACER E2 anisotropic/inception adapter | 89.49% | 90.94% | **83.23%** | strongest cross-data signal, weak test EM |
| PACER E3 coordinate-attention adapter | 91.20% | 92.99% | 82.79% | lower OOB sampling, no test gain |

**Source:** `pacer_runtime/experiement/PACER_E0_E6_20261109/summary_seed44.json`.

### 3.2. What these results establish

The seed-44 results establish only the following:

1. The current PACER control does not beat PP-OCRv4 on the in-domain test split.
2. The current PACER control does not beat PP-OCRv4 on cross-data.
3. The E2 adapter is a useful cross-data diagnostic because it approaches the reference, but it is not a successful final model.
4. Adding a small adapter is not automatically beneficial; E1, E2, and E3 trade metrics differently.
5. The next experiments should inspect representation and alignment, not simply increase parameter count.

They do **not** establish that PPLCNetV3 is the sole bottleneck or that SVTR must be removed.

### 3.3. Why validation EM is not the headline

The current project has already observed a validation-to-test mismatch. A model can improve validation EM while remaining below PP-OCRv4 on test and cross-data. Therefore:

- validation selects the checkpoint;
- test and cross-data remain frozen until selection is complete;
- the final claim uses confirmation-seed means, not one favorable seed.

---

## 4. PP-OCRv4 component diagnosis

### 4.1. Scope of the diagnosis

The exact PP-OCRv4 implementation is a system containing preprocessing, PPLCNetV3-derived feature extraction, SVTR-LCNet-style sequence recognition, and CTC/auxiliary recognition components. A component diagnosis must distinguish:

- a general limitation documented in the literature;
- a property of the implementation used in this project; and
- a failure mode directly measured on water-meter data.

The table below therefore uses calibrated language: **published trade-off**, **WMD evidence**, and **working hypothesis**.

### 4.2. Component-to-problem matrix

| Claim ID | PP-OCRv4 component or property | Published evidence | WMD evidence | Proposed response | Status |
|---|---|---|---|---|---|
| `CLM-BB-01` | PPLCNetV3 lightweight convolution | PP-OCRv3 presents SVTR-LCNet as a lightweight recognition design and reports an accuracy/efficiency trade-off in its ablations ([PP-OCRv3, Sec. 4](https://arxiv.org/abs/2206.03001)) | E1/E2/E3 adapters did not give a stable test gain; E2 gave a cross-data signal | Improve late spatial/channel representation while preserving early pretrained stages | `MIXED` |
| `CLM-BB-02` | Fixed late-stage spatial mixing | The external literature motivates separating spatial mixing mechanisms, but does not prove that a fixed kernel fails on WMD | PACER diagnostics track pitch/local sampling; long and repeated sequences remain diagnostic groups | Test directional spatial branches and pitch-conditioned local evidence | `DESIGNED` |
| `CLM-BB-03` | Pointwise channel projection | StarNet motivates multiplicative channel interaction as a compact mechanism; it does not establish an OCR gain | E1 did not improve test EM, so Star-like interaction alone is not sufficient | Test gated channel interaction as one branch plus a capacity-matched control | `MIXED` |
| `CLM-BB-04` | Attention/pooling without explicit row selection | Generic attention literature motivates positional preservation, but no checked source proves a PPLCNetv3 defect here | E3 changed pitch/OOB diagnostics but did not beat PP-OCRv4 | Test learned row/axis weighting before sequence collapse | `MIXED` |
| `CLM-NK-01` | SVTR-style 2D-to-sequence arrangement | SVTR defines visual sequence recognition; SVTRv2 introduces Feature Rearrangement to improve visual features for CTC alignment ([SVTR](https://arxiv.org/abs/2205.00159), [SVTRv2, Sec. 3](https://arxiv.org/abs/2411.15858)) | PACER CTC behavior is sensitive to valid width and sequence alignment | Test vertical-aware row rearrangement before CTC | `MIXED` |
| `CLM-NK-02` | Global sequence mixing and placement | PP-OCRv3 reports lightweight SVTR-LCNet design trade-offs ([PP-OCRv3, Sec. 4](https://arxiv.org/abs/2206.03001)) | PACER has not transferred validation gains into stable test gains | Test explicit horizontal mixing with a residual local branch | `MIXED` |
| `CLM-AL-01` | 1D CTC decoding | SVTRv2 explicitly targets feature organization for CTC alignment ([SVTRv2](https://arxiv.org/abs/2411.15858)) | Unmasked PACER produced padding-related insertion errors; valid-width masking was essential | Keep CTC, improve feature arrangement, and mask invalid timesteps | `MEASURED` |
| `CLM-AL-02` | Right-side padded regions | This is a project-boundary issue rather than a claim that CTC itself is defective | Valid-width masking reduced insertion behavior in the current pipeline | Propagate valid width through training and evaluation | `MEASURED` |

**Important:** `CLM-BB-01` does not say “PPLCNetV3 is bad.” It says that its lightweight trade-off makes a late-stage replacement worth testing under a controlled protocol.

### 4.3. What PACER-Net v2 does not claim about PP-OCRv4

PACER-Net v2 does not claim that:

- depthwise convolution is inherently inaccurate;
- PPLCNetV3 is obsolete for every OCR task;
- SVTR is worse than every alternative neck;
- CTC is invalid for numeric meter recognition;
- attention or large kernels automatically improve accuracy.

The claim under test is conditional: **a task-matched spatial-channel and sequence-arrangement design may be better for this water-meter distribution than the current lightweight configuration.**

---

## 5. Evidence base for the proposed design

### 5.1. Official OCR and sequence-recognition evidence

The proposal uses the following external evidence families:

1. **PP-OCRv3 and SVTR-LCNet studies** document the practical accuracy-versus-speed trade-off when lightweight sequence recognition reduces or relocates global mixing. This motivates measuring a stronger late representation rather than assuming the lightweight neck is optimal for accuracy.
2. **SVTR and SVTRv2 research** treats feature arrangement and sequence alignment as first-class design problems. This motivates vertical-aware rearrangement before CTC rather than a blind 2D flattening operation.
3. **Later lightweight OCR designs** separate spatial token mixing from channel mixing and use structural or reparameterized blocks. This motivates a factorized spatial-channel block rather than a single undifferentiated convolution.

These papers support the problem framing. They do not prove a gain on WMD.

### 5.2. Generic backbone evidence

The design also draws from three generic observations in lightweight vision research:

- anisotropic horizontal and vertical branches can encode directional structure explicitly;
- multiplicative or gated channel interaction can express content-dependent feature selection;
- depthwise convolution's efficiency comes with a memory-access and capacity trade-off that should be measured with both accuracy and latency.

These observations justify candidate mechanisms, not the final architecture. Capacity-matched controls are mandatory.

### 5.3. Project-specific evidence

The strongest project-specific evidence is:

1. **Valid-width masking is necessary.** The current pipeline observed insertion errors from padded regions when invalid timesteps were not masked.
2. **Gated local/global fusion is safer than ungated fusion.** The prior ungated PACER variant showed unstable pitch behavior and more out-of-bounds sampling.
3. **Cross-data and test behavior differ.** E2 improved the cross-data signal but degraded test EM, showing that a module can improve domain robustness while harming in-domain generalization.
4. **Long sequences are diagnostic.** The project tracks 6- and 7-digit behavior because full-sequence EM magnifies a single token error.

These observations directly motivate the protocol and diagnostics in this document.

### 5.4. Evidence registry

| Claim ID | Claim supported by the evidence | Source or run | Locator | Evidence status | Residual gap |
|---|---|---|---|---|---|
| `CLM-EV-01` | SVTR-LCNet is a lightweight recognition design with an accuracy/efficiency trade-off | PP-OCRv3 | Original paper, SVTR-LCNet design and ablation discussion | `PUBLISHED` | The trade-off is not a proof that PPLCNetV3 is the WMD bottleneck |
| `CLM-EV-02` | SVTR is a visual sequence-recognition formulation for scene text | SVTR | Original paper, architecture and visual sequence modeling sections | `PUBLISHED` | Scene-text evidence does not establish numeric meter superiority |
| `CLM-EV-03` | Feature rearrangement is proposed as a way to make visual features more suitable for CTC | SVTRv2 | Original paper, Feature Rearrangement Module section | `PUBLISHED` | The WMD benefit still needs an isolated S3 run |
| `CLM-EV-04` | Padding can create insertion errors when invalid timesteps are exposed | PACER current pipeline | `pacer_runtime/pacer/PACER_VALID_WIDTH.md` and PACER evaluation records | `MEASURED` | Scope is limited to the current preprocessing and decoder path |
| `CLM-EV-05` | The seed-44 PACER adapters did not beat PP-OCRv4 on test EM | PACER E0-E3 | `summary_seed44.json`, `test_em` | `MEASURED` | One seed is not a multi-seed estimate |
| `CLM-EV-06` | E2 is the strongest current cross-data adapter signal but remains below the reference | PACER E2 | `summary_seed44.json`, `E2_inception_dw_seed44.cross_em` | `MEASURED` | The result may reflect a test/cross-domain trade-off rather than a causal mechanism |
| `CLM-EV-07` | PACER-Net v2 directional mixing will improve late feature quality | Proposed S1 | No run yet | `NOT_RUN` | Need a capacity-matched control and step-0 identity check |
| `CLM-EV-08` | PARN row rearrangement will improve CTC alignment | Proposed S3 | No run yet | `NOT_RUN` | Need alignment error counts and length-stratified results |

The registry is deliberately conservative: a paper can support a mechanism, but only a WMD run can support a WMD performance claim.

---

## 6. Design principles

The architecture follows six principles.

### P1. Preserve pretrained evidence first

Keep early PPLCNetV3 stages and introduce late changes as zero-initialized residual adapters before considering a full replacement.

**Why:** a full backbone replacement would confound architecture design with loss of pretrained weights and optimization behavior.

### P2. Separate spatial mixing from channel mixing

Use explicit directional spatial branches and a separate nonlinear channel branch.

**Why:** the water-meter image has two different geometric axes: horizontal digit order and vertical wheel-transition structure.

### P3. Keep the horizontal sequence task explicit

Use a sequence neck after feature extraction, but learn how vertical evidence is aggregated instead of discarding it through a fixed reduction.

**Why:** the output is a left-to-right digit sequence, but each digit is a 2D mechanical wheel region.

### P4. Keep local evidence gated

Fuse pitch-conditioned local evidence through a content-dependent residual gate.

**Why:** local sampling is useful only when its sampled region is reliable; ungated addition can amplify bad samples and padding.

### P5. Keep valid-width masking mandatory

Mask invalid timesteps in both loss and decoding.

**Why:** this is already a measured WMD requirement, not a speculative architectural preference.

### P6. Prefer falsifiable modules over a monolith

Every new module must have a capacity-matched control and an isolated screening arm.

**Why:** a combined backbone-plus-neck result cannot identify the cause of a gain or regression.

---

## 7. Proposed architecture

```mermaid
flowchart TD
    I[Water-meter crop<br/>B x 3 x 48 x 320]
      --> W[Valid-width tracking]

    W --> S[Shared stem<br/>low-level edges and strokes]
    S --> E[Early PPLCNet-compatible stages]

    E --> H[High-resolution feature<br/>strokes and boundaries]
    E --> M[Mid-resolution feature<br/>digit spacing]
    E --> G[Semantic feature<br/>global context]

    H --> HS[Horizontal / vertical<br/>spatial mixer]
    M --> MS[Multi-scale spatial mixer]
    G --> CH[Nonlinear channel mixer]

    HS --> F[Cross-scale gated fusion]
    MS --> F
    CH --> F

    F --> R[Vertical-aware<br/>feature rearrangement]
    F --> P[Pitch estimator]
    H --> P

    P --> A[Pitch-adaptive local sampling]
    F --> A
    R --> X[Horizontal axial sequence mixer]
    A --> L[Local character evidence]

    X --> Q[Content-dependent<br/>local/global gate]
    L --> Q
    Q --> K[Valid-width timestep mask]
    K --> C[Numeric CTC head]
    C --> O[Variable-length digit sequence]

    classDef backbone fill:#e8f1ff,stroke:#2563eb,color:#111827;
    classDef neck fill:#ecfdf5,stroke:#059669,color:#111827;
    classDef alignment fill:#fff7ed,stroke:#ea580c,color:#111827;
    classDef output fill:#f5f3ff,stroke:#7c3aed,color:#111827;

    class S,E,H,M,G,HS,MS,CH,F backbone;
    class R,P,A,X,L,Q neck;
    class W,K alignment;
    class C,O output;
```

### 7.1. Why these components are together

The components are coupled by a specific causal chain:

```text
Directional late feature quality
        |
        v
Better stroke / boundary / wheel-transition evidence
        |
        v
More reliable pitch and vertical row weighting
        |
        v
Better local evidence and sequence arrangement
        |
        v
Fewer CTC insertion, deletion, and last-digit errors
```

This is a hypothesis chain, not a result. The experiment tree must break it into isolated tests.

---

## 8. Backbone specification

### 8.1. Hybrid replacement boundary

The first version keeps early stages and modifies late stages:

```mermaid
flowchart LR
    X[Input] --> S[Stem]
    S --> A[Early stage 1]
    A --> B[Early stage 2]
    B --> C[Early stage 3]
    C --> D[Late stage 4<br/>PACER block]
    D --> E[Late stage 5<br/>PACER block]

    D --> H[High-resolution tap]
    E --> G[Semantic tap]
    H --> F[Cross-scale fusion]
    G --> F
    F --> N[PARN neck]
```

### 8.2. Why not replace PPLCNetV3 completely first?

A complete replacement would change at least four variables at once:

- pretrained weight compatibility;
- feature resolution and channel widths;
- optimization landscape;
- spatial/channel inductive bias.

The hybrid design changes mainly the late representation while preserving early low-level features. If the hybrid arm fails, the failure is easier to attribute. If it succeeds, a later full replacement can test whether the gain survives without pretrained late-stage features.

### 8.3. PACER Spatial-Channel Block

```mermaid
flowchart TD
    Y[Input feature Y]
    Y --> H[Depthwise horizontal mixer<br/>1 x 7]
    Y --> V[Depthwise vertical mixer<br/>5 x 1]
    Y --> I[Identity branch]
    Y --> C[Content-dependent<br/>channel mixer]

    H --> SF[Spatial fusion]
    V --> SF
    I --> SF
    SF --> SG[Spatial projection / gate]
    C --> CG[Channel projection / gate]

    SG --> RF[Residual fusion]
    CG --> RF
    Y --> RF
    RF --> O[Output feature]
```

### 8.4. Spatial branch

For a 2D feature tensor `Y`:

$$
S(Y) = W_h *_{dw} Y + W_v *_{dw} Y + \alpha Y
$$

- `W_h` is a `1 x 7` depthwise branch for horizontal spacing and neighboring digit context.
- `W_v` is a `5 x 1` depthwise branch for vertical wheel-transition evidence.
- `alpha Y` preserves the identity path.

The directional interpretation is task-specific:

- the horizontal axis follows the output order of the meter digits;
- the vertical axis contains wheel roll, partial glyph exposure, and top/bottom boundary changes.

The kernels are not assumed to be optimal. `1 x 7`, `5 x 1`, smaller kernels, and a capacity-matched control must be compared.

### 8.5. Channel branch

The proposed gated channel interaction is:

$$
C(Y) = W_o\left(\operatorname{GELU}(W_aY) \odot \sigma(W_bY)\right)
$$

This is chosen to test whether content-dependent channel interactions help distinguish similar digit appearances. It is not justified by the E1 result alone: E1 did not improve test EM, so a Star-like channel mixer must be treated as a control or subcomponent, not as a proven solution.

### 8.6. Residual identity guarantee

The screening block uses:

$$
Y_{out} = Y + \lambda_s S(Y) + \lambda_c C(Y)
$$

At step 0:

- `lambda_s = 0`;
- `lambda_c = 0`;
- output projections are zero-initialized;
- the step-0 output must match the pretrained output within the predefined numerical tolerance.

This identity test is required before training. If the block becomes a full replacement, it must be evaluated under a separate protocol and must not be compared as if it were an identity-preserving adapter.

---

## 9. Multi-resolution feature branches

### 9.1. High-resolution branch

**Problem addressed:** late feature maps may lose fine stroke and boundary evidence before local sampling.

```text
blocks4 / high-resolution output
        |
1 x 7 horizontal + 5 x 1 vertical + identity
        |
channel gate
        |
F_h: local stroke and boundary feature
```

**Why this branch is needed:** PACER local sampling already consumes high-resolution evidence. Improving the quality and directional structure of that evidence is more targeted than adding another decoder head.

**What remains unproven:** whether the current blocks4 resolution is the actual source of the test gap. The ablation must compare the adapter against a same-capacity generic residual block.

### 9.2. Mid-resolution branch

**Problem addressed:** digit spacing and local context require a wider receptive field than an isolated high-resolution feature.

```text
mid-stage output
        |
parallel spatial scales
        |
1 x 1 projection
        |
F_m: spacing-aware feature
```

This branch is intended to help repeated digits and long sequences, but it must not be allowed to change the output length or dictionary.

### 9.3. Semantic branch

**Problem addressed:** local evidence alone can be ambiguous for visually similar digits.

```text
late semantic output
        |
1 x 1 projection
        |
nonlinear channel interaction
        |
axis-aware positional gate
        |
F_s: semantic context
```

Coordinate or axis-aware attention is restricted to this branch in the first arm. The restriction avoids repeatedly applying global pooling or positional gating throughout the network.

### 9.4. Cross-scale fusion

After alignment to a common resolution:

$$
F_{fused} = F_h + g \odot W_f\left[ F_h, \operatorname{Up}(F_m), \operatorname{Up}(F_s) \right]
$$

$$
 g = \sigma\left(W_g\left[ F_h, \operatorname{Up}(F_m), \operatorname{Up}(F_s) \right]\right)
$$

The fusion gate must be logged. A model that always suppresses one branch has not demonstrated useful multi-resolution fusion.

---

## 10. Neck specification: PARN

PARN stands for **Pitch-Adaptive Rearrangement Neck**. It has three separable operations:

1. learned vertical-aware feature rearrangement;
2. horizontal sequence modeling with vertical evidence;
3. pitch-conditioned local/global fusion.

```mermaid
flowchart TD
    F[2D fused feature F]
      --> RS[Row score network]
    RS --> RA[Weighted row aggregation]
    RA --> Z[Base sequence Z_t]

    F --> PH[Pitch head]
    PH --> D[Pitch d_hat_t]
    D --> SA[Adaptive horizontal sampling]
    F --> SA
    SA --> R[Local evidence R_t]

    Z --> HM[Horizontal sequence mixer]
    F --> VG[Vertical evidence gate]
    HM --> AX[Axial sequence feature]
    VG --> AX

    AX --> G[Local/global gate]
    R --> G
    G --> M[Valid-width mask]
    M --> C[CTC logits]
```

### 10.1. Why not simply use the existing SVTR neck?

The proposal does not assume SVTR is wrong. It targets a specific uncertainty:

> Does the current feature arrangement preserve enough vertical wheel evidence before the sequence is decoded as a horizontal CTC stream?

The answer must be measured with an isolated rearrangement arm and a capacity-matched neck control. If the rearrangement arm fails, the project should retain the existing SVTR neck rather than replace it for novelty reasons.

---

## 11. Vertical-aware feature rearrangement

For a fused feature map `F`:

$$
Z_t = \sum_{r=1}^{H} a_{t,r}F_{r,t}
$$

where:

$$
\sum_{r=1}^{H} a_{t,r}=1, \qquad a_{t,r}=\operatorname{softmax}_r(q(F_{:,t}))
$$

```text
F[B, C, H, W]
        |
row scoring at each horizontal position
        |
softmax across H
        |
weighted row aggregation
        |
Z[B, T, D]
```

### Problem addressed

A fixed average or fixed pooling across rows can suppress a digit's useful vertical region when:

- the wheel is between two numeral positions;
- the crop is vertically shifted;
- the visible glyph occupies only part of the wheel;
- top and bottom regions have different domain-specific artifacts.

### Evidence status

- **Published basis:** SVTRv2-style work treats feature rearrangement as relevant to CTC alignment.
- **WMD basis:** valid-width masking and local evidence diagnostics show that sequence representation is a practical bottleneck.
- **Unproven part:** learned row weighting will improve WMD test EM.

---

## 12. Axial sequence encoder

The axial encoder separates horizontal sequence context from vertical evidence.

$$
H_t = \operatorname{Mix}_h(Z_{t-k}, \ldots, Z_t, \ldots, Z_{t+k})
$$

$$
 v_t = \sigma(W_vF_t)
$$

$$
 Z_t^{axial} = H_t + v_t \odot W_rF_t
$$

- `Mix_h` models neighboring digit positions, separators, and repeated digits.
- `v_t` preserves a content-dependent contribution from the 2D feature.

The first implementation should be residual and zero-initialized. A full non-residual axial replacement would mix architecture and optimization effects.

---

## 13. Pitch estimator and local evidence

### 13.1. Pitch estimator

$$
\hat d_t = d_{min} + (d_{max}-d_{min})\sigma\left(f_{pitch}(F_h,F_s)_t\right)
$$

Pitch represents a soft local spacing scale. It does not determine the number of digits and does not replace CTC alignment.

### 13.2. Adaptive sampling

For offsets:

$$
 a = [-0.4,-0.2,0,0.2,0.4]
$$

sampling locations are:

$$
 x_{t,k}=t+a_k\hat d_t
$$

and local evidence is:

$$
 R_t = \sum_k w_{t,k}\operatorname{Sample}(F_h,x_{t,k})
$$

with:

$$
 w_t=\operatorname{softmax}\left(f_w(F_h,F_s)_t\right)
$$

### 13.3. Why retain pitch in v2?

Pitch is retained because the current PACER design provides a task-specific mechanism for adapting local context to character spacing. Removing it while changing the backbone and neck would lose the project’s main inductive-bias contribution.

However, pitch must remain gated and measurable. The following diagnostics are mandatory:

- `pitch_mean`;
- `pitch_std`;
- `sample_oob_fraction`;
- `point_entropy`;
- `point_spread_mean`;
- `gate_mean`.

A candidate with a higher score but saturated pitch or excessive OOB sampling is not automatically an improvement.

---

## 14. Local/global gated fusion

The fusion is:

$$
Z_t^{final}=Z_t^{axial}+\gamma_tW_rR_t
$$

$$
\gamma_t=\sigma\left(f_\gamma(Z_t^{axial},R_t)\right)
$$

### Problem addressed

Local evidence can be unreliable near:

- crop boundaries;
- padded regions;
- wheel transitions;
- low-contrast or partially visible glyphs.

The gate lets the model prefer global sequence context when local sampling is unreliable.

### Evidence status

- **WMD observation:** the earlier ungated PACER path was unstable, with pitch saturation and more OOB sampling.
- **Design consequence:** ungated addition is not the default in v2.
- **Remaining test:** the gate must be evaluated against a capacity-matched ungated control.

---

## 15. Valid-width CTC masking

Valid-width masking is a locked requirement, not an optional architectural feature.

For sample `i`:

$$
 r_i=\frac{valid\_width_i}{resized\_width}
$$

$$
 T_i^{valid}=\left\lfloor r_iT\right\rfloor
$$

Timesteps after `T_i_valid` are masked before CTC loss and decoding.

```mermaid
flowchart LR
    L[Sequence logits<br/>B x T x (V + 1)]
      --> M[Valid-width mask<br/>B x T]
    M --> LC[Masked CTC loss]
    M --> D[Masked CTC decode]
    LC --> E[EM and CER]
    D --> E
```

### Problem addressed in the current pipeline

When padded right-hand regions are available to the decoder, they can emit extra digits and create insertion errors. This effect has already been observed in the current PACER work.

A run without valid-width masking is not a comparable PACER-Net v2 run.

---

## 16. Loss and optimization contract

### 16.1. Default objective

The default objective remains numeric CTC:

$$
\mathcal{L}=\mathcal{L}_{CTC}
$$

If the current config contains an auxiliary head, its loss and weight must remain identical between control and candidate. Backbone, neck, and loss should not all change in one screening arm.

### 16.2. Optional pitch regularization

Pitch regularization is **not** part of the first screening arm:

$$
\mathcal{L}_{total}=\mathcal{L}_{CTC}+\lambda_p\mathcal{L}_{pitch}
$$

It may be tested later only if a valid pitch target or pre-registered proxy is available. It must not be added after observing test results simply to make the pitch statistics look plausible.

### 16.3. Required loss logging

Each training run must expose:

- `CTCLoss`;
- auxiliary loss, if enabled;
- total `loss`;
- learning rate;
- training normalized edit distance;
- validation EM and CER at evaluation steps.

Loss curves diagnose optimization and overfitting; they do not replace frozen test and cross-data evaluation.

---

## 17. Experiment protocol

### 17.1. Locked screening protocol

| Item | Value |
|---|---|
| Input canvas | `48 x 320` |
| Dictionary | fixed digits-only dictionary |
| Maximum text length | 10 |
| Valid-width masking | enabled in train and evaluation |
| Optimizer | Adam, matching the calibrated control |
| Learning rate | `0.00025` for the calibrated control; any change gets a new control ID |
| Epochs | 20 for screening |
| Batch size | exactly the value in the registered control config |
| Device | `gpu:0` |
| Checkpoint selection | validation only |
| Headline evaluation | in-domain test and cross-data after selection |
| First screening seed | 44 |
| Confirmation | at least seeds 42, 43, and 44 for the final candidate |

The protocol must be read from the registered runtime config. The value must not be described as locked if the config has not yet been registered.

### 17.2. Required metrics

Report:

- full-sequence EM;
- CER;
- sequence-length accuracy;
- EM by length;
- separate 6-digit and 7-digit EM;
- repeated-digit EM;
- insertion, deletion, and substitution counts;
- last-digit error rate;
- cross-data EM and CER;
- parameter count;
- latency on the same hardware;
- PACER pitch and sampling diagnostics.

### 17.3. Checkpoint and split rules

1. Validation selects the checkpoint.
2. Test and cross-data remain frozen until selection is complete.
3. Test and cross-data cannot be used to tune a hyperparameter in the same run.
4. Every run stores the effective runtime config and source manifest.

---

## 18. Screening experiment tree

```mermaid
flowchart TD
    A[PP-OCRv4 reference<br/>94.19 test EM<br/>83.41 cross EM]
    B[PACER B4 control<br/>92.99 test EM<br/>81.66 cross EM]

    B --> S0[S0 calibrated PACER control]
    B --> S1[S1 spatial-channel backbone adapter]
    B --> S2[S2 capacity-matched backbone MLP control]
    B --> S3[S3 vertical-aware rearrangement]
    B --> S4[S4 axial sequence mixer]
    B --> S5[S5 capacity-matched neck control]

    S0 --> R{Protocol and diagnostics valid?}
    S1 --> R
    S2 --> R
    S3 --> R
    S4 --> R
    S5 --> R

    R -->|no| X[Record failure and diagnose]
    R -->|yes| P[Promote independent winner]
    P --> C[Combine only promoted backbone and neck]
    C --> M[Three-seed confirmation]
    M --> G{Mean test EM > 94.19<br/>and mean cross EM > 83.41?}
    G -->|yes| F[Final candidate]
    G -->|no| N[Error-driven next experiment]
```

### 18.1. Screening arms

| ID | Backbone | Neck | Question |
|---|---|---|---|
| `S0` | current PACER backbone | current PACER/SVTR path | What is the calibrated control? |
| `S1` | PACER spatial-channel adapter | current neck | Does late spatial/channel representation help? |
| `S2` | capacity-matched additive MLP | current neck | Is any gain only extra capacity? |
| `S3` | current backbone | vertical-aware rearrangement | Does learned row selection help CTC features? |
| `S4` | current backbone | axial sequence mixer | Does explicit horizontal sequence mixing help? |
| `S5` | current backbone | capacity-matched generic neck block | Is the S3/S4 effect architectural or capacity-only? |
| `S6` | promoted backbone | promoted neck | Does the combination beat both references? |

### 18.2. Promotion rule

An arm can be promoted only if:

1. its runtime config matches the locked protocol;
2. step-0 identity checks pass where identity initialization is promised;
3. all validation, test, and cross-data evaluations complete;
4. no abnormal pitch saturation or OOB sampling is observed;
5. the result is not explained only by a parameter-count increase;
6. the error breakdown supports the proposed mechanism.

A final claim requires multi-seed confirmation.

### 18.3. Experiment ledger

| Experiment ID | Planned change | Planned comparison | Required artifacts | Negative-result rule | Status |
|---|---|---|---|---|---|
| `S0-s44` | calibrated PACER control | current E0 protocol | runtime config, train log, valid/test/cross metrics | preserve any regression as control evidence | `DESIGNED` |
| `S1-s44` | spatial-channel late-backbone adapter | paired `S2-s44` capacity control | step-0 identity check, loss log, diagnostics, metrics | reject if test/cross regression is unexplained | `DESIGNED` |
| `S2-s44` | additive MLP capacity control | paired `S1-s44` | same parameter budget and protocol | preserve if it matches or beats S1; this falsifies architecture-specific gain | `DESIGNED` |
| `S3-s44` | vertical-aware rearrangement | paired `S5-s44` neck control | row-weight statistics, alignment/error breakdown, metrics | preserve failure; do not combine with S1 after a null result | `DESIGNED` |
| `S4-s44` | axial sequence mixer | current neck control | length metrics, boundary errors, loss curves | preserve failure and inspect whether mixing harms long sequences | `DESIGNED` |
| `S6-s42/43/44` | promoted backbone plus neck | paired promoted control | all provenance and three-seed summary | no final claim if the mean misses either target | `DESIGNED` |

The ledger distinguishes **planned** from **executed**. A row becomes `MEASURED` only after its artifacts and metric files are present.

---

## 19. Risk register

| Risk ID | Failure description | Existing control | Evidence status | Residual gap |
|---|---|---|---|---|
| `R-01` | A validation gain does not transfer to frozen test/cross-data | frozen split policy and three-seed confirmation | `MEASURED` for the observed mismatch; `DESIGNED` for v2 control | current v2 has not run |
| `R-02` | Adapter adds capacity rather than useful inductive bias | capacity-matched S2 and S5 controls | `DESIGNED` | exact equal-parameter implementation still required |
| `R-03` | Zero-initialized adapter is not actually identity at step 0 | numerical output parity check | `DESIGNED` for v2 | check must run against the exact checkpoint and batch |
| `R-04` | Pitch saturates or sampling moves out of bounds | pitch diagnostics and gated fusion | `MEASURED` for prior instability; `DESIGNED` for v2 | effectiveness of the new block is untested |
| `R-05` | Cross-data improvement is obtained by harming in-domain accuracy | paired test/cross reporting | `MEASURED` in E2 trade-off; `DESIGNED` for v2 | multi-seed confidence is missing |
| `R-06` | Cross-data evaluator uses the wrong image root | separate cross-image-root runner argument | `DESIGNED` | registered run must complete cross evaluation |
| `R-07` | Training loss is unavailable for diagnosis | native Paddle loss fields and persisted logs | `MEASURED` in current E0 log | Trackio integration is not required and is not assumed |
| `R-08` | Literature claim is stronger than the checked source supports | evidence registry with locator and source tier | `DESIGNED` | final paper still needs complete verified bibliography |
| `R-09` | A combined model hides which component caused a result | independent screening arms before S6 | `DESIGNED` | no v2 independent arms have run |

Risk status records what has been verified, not what the design intends to guarantee.

---

## 20. Failure diagnostics

### 20.1. Backbone diagnostics

| Symptom | Interpretation to test | Required analysis |
|---|---|---|
| CER improves but EM does not | one token error still breaks full sequence | edit counts, length EM, last-digit errors |
| Test decreases while cross-data increases | domain trade-off or over-regularization | paired error categories and feature statistics |
| 6/7-digit EM decreases | insufficient sequence evidence or resolution | timestep count, valid ratios, length breakdown |
| Pitch spread or OOB fraction increases | unstable high-resolution features | pitch diagnostics and gate distribution |
| Validation rises early then falls | overfitting or excessive adapter freedom | train/validation loss and best epoch |

### 20.2. Neck diagnostics

| Symptom | Interpretation to test | Required analysis |
|---|---|---|
| Right-padding insertions | mask is missing or applied too late | masked versus unmasked logits |
| Repeated digits fail | local evidence or blank emission is weak | repeated-digit EM and alignment cases |
| Last digit fails | right boundary or valid-width propagation issue | boundary error rate and valid-width bins |
| Long sequence fails | sequence representation is too compressed | EM by length and CTC path inspection |
| Cross-data CER rises | rearrangement is domain-specific | row-weight entropy and cross-data breakdown |

---

## 21. Reproducibility contract

Each registered run must preserve:

```text
runs/<experiment_id>/
├── runtime.yml
├── source_manifest.json
├── train.log
├── loss_history.jsonl
├── validation_metrics.json
├── test_metrics.json
├── cross_metrics.json
├── pacer_diagnostics.json
└── model/
    └── best_accuracy.*
```

`source_manifest.json` must hash:

- experiment config;
- runner;
- PACER custom modules;
- relevant PaddleOCR files;
- train, validation, test, and cross-data manifests.

Direct runs are allowed for debugging, but a final registered claim requires an immutable config and equivalent provenance.

---

## 22. Acceptance criteria

PACER-Net v2 meets the research target only when all conditions hold:

- [ ] mean in-domain test EM across confirmation seeds is greater than 94.19%;
- [ ] mean cross-data EM across confirmation seeds is greater than 83.41%;
- [ ] validation is used only for checkpoint selection;
- [ ] valid-width masking is enabled in training and evaluation;
- [ ] no test-set tuning occurs after protocol lock;
- [ ] long-sequence metrics do not degrade without an explicitly documented trade-off;
- [ ] loss, EM, CER, and PACER diagnostics are stored;
- [ ] parameter count and latency are reported;
- [ ] source, config, checkpoint, and manifest provenance is stored;
- [ ] the final candidate is reproduced on at least three seeds.

---

## 23. References and provenance

### 23.1. Project provenance

- PACER seed-44 results: `pacer_runtime/experiement/PACER_E0_E6_20261109/summary_seed44.json`.
- PACER training log and loss fields: `pacer_runtime/runs/E0_lr25_seed44/train_and_eval.log`.
- Current PACER valid-width design: `pacer_runtime/pacer/PACER_VALID_WIDTH.md`.
- Current PACER runner: `pacer_runtime/scripts/run_pacer_experiment.py`.
- Prior project architecture/proposal documents: `reports/MeterHG_SVTR_Proposal.md` and `reports/MeterSVTR_Branch1_InductiveBiases_Proposal.md`.

### 23.2. Verified external bibliography

The following entries are the currently verified minimum bibliography for the claims in this draft. The final paper still requires a full source-text archive, exact section/page locators, and a completed citation audit.

| Source ID | Citation | Identifier | Claim scope | Verification status |
|---|---|---|---|---|
| `SRC-PPOCRV3` | Li et al., *PP-OCRv3: More Attempts for the Improvement of Ultra Lightweight OCR System* (2022) | [arXiv:2206.03001](https://arxiv.org/abs/2206.03001) | PP-OCR lineage, SVTR-LCNet, lightweight accuracy/efficiency design | metadata and abstract verified; full-text locator pending |
| `SRC-SVTR` | Du et al., *SVTR: Scene Text Recognition with a Single Visual Model* (2022) | [arXiv:2205.00159](https://arxiv.org/abs/2205.00159) | visual sequence-recognition formulation | metadata and abstract verified; full-text locator pending |
| `SRC-SVTRV2` | Du et al., *SVTRv2: CTC Beats Encoder-Decoder Models in Scene Text Recognition* (2024; ICCV 2025) | [arXiv:2411.15858](https://arxiv.org/abs/2411.15858) | Feature Rearrangement Module and CTC-oriented feature organization | metadata and abstract verified; full-text locator pending |
| `SRC-INCEPTIONNEXT` | Yu et al., *InceptionNeXt: When Inception Meets ConvNeXt* (2023) | [arXiv:2303.03667](https://arxiv.org/abs/2303.03667) | directional spatial-mixing candidate | metadata should be rechecked before final manuscript |
| `SRC-STARNET` | Ma et al., *Rewrite the Stars* / StarNet (2024) | [arXiv:2403.19967](https://arxiv.org/abs/2403.19967) | multiplicative channel-interaction comparison point | metadata should be rechecked before final manuscript |
| `SRC-FASTERNET` | FasterNet / partial-convolution work | identifier and title unresolved in this draft | deployment and memory-access motivation only | excluded from final claims until verified |

**Citation discipline:**

- The verified OCR sources support the problem framing, not a guaranteed WMD gain.
- InceptionNeXt and StarNet support candidate mechanisms, not the PACER contribution by themselves.
- A source reviewed only through an abstract cannot support detailed claims about an ablation table, limitation, or implementation detail; those claims require a full-text locator.
- Unresolved or unchecked references must not be presented as verified evidence.

### 23.3. Material Passport and provenance

| Field | Value for this draft |
|---|---|
| `artifact` | `PACER_Net_v2_Specification.md` |
| `producing_mode` | evidence-based narrative/integrative architecture review |
| `verification_state` | draft; source metadata partially verified; local experiment claims cross-checked |
| `upstream_project_results` | `summary_seed44.json`, PACER logs, valid-width documentation |
| `external_source_snapshot` | not archived in the project yet |
| `content_hash` | compute when the draft is locked |
| `reproducibility_lock` | literature and local-file hashes required before publication |
| `known_limitations` | no systematic-review coverage claim; no PACER-Net v2 run; some bibliography locators pending |

### 23.4. AI-use disclosure

AI assistance was used to organize the architecture specification, classify evidence status, draft Mermaid diagrams, and propose experiment controls. The project owner remains responsible for verifying every paper, locator, equation, implementation detail, and reported metric before using this document as a manuscript or preregistration.

These references justify candidate mechanisms and failure analyses. They do not establish that PACER-Net v2 will beat PP-OCRv4 on WMD. Only the locked experiments can establish that.

---

## 24. Review decisions required before implementation

1. Should the first implementation be a zero-initialized adapter only, or should a full replacement arm be prepared after the adapter screen?
2. What exact tensor shapes will be locked for `F_h`, `F_m`, `F_s`, `F_fused`, `T`, and `D`?
3. Should S3 isolate only vertical-aware row rearrangement before S4 tests axial mixing?
4. Should the current SVTR neck remain the control in every backbone arm?
5. Should a 2D-CTC arm remain deferred until PARN either succeeds or fails?
6. What exact batch size and runtime command will be registered in `orx`?
7. Will the final confirmation use seeds 42, 43, and 44 for the top candidate and its paired control?

---

## 25. Decision gate

```mermaid
flowchart LR
    R[Review evidence-based spec]
      --> K[Lock shapes and protocol]
    K --> I[Implement one isolated arm]
    I --> Q[Run syntax and step-0 identity checks]
    Q --> O[Register immutable orx experiment]
    O --> T[Train screening arm]
    T --> E[Evaluate validation, test, and cross-data]
    E --> D[Review loss, errors, and diagnostics]
    D -->|promote| N[Run next isolated arm]
    D -->|reject| X[Record negative result]
```

No combined backbone-plus-neck training should start before the independent screening arms are evaluated.
