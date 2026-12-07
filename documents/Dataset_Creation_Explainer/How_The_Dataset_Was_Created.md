# PD Fall-Risk Dataset: Summary for Clinical Discussion

*A plain-language overview of how our dataset is built, the limitation we've found, what we're
considering doing about it, and where we'd like clinical input.*

> A more detailed, technical version of this document (with code references and modeling
> specifics) is available in `Technical_Deep_Dive.md` in this same folder for the research team.

---

## 1. How is a "usable record" currently built?

At each clinic visit, several assessments are given — a motor exam, a memory test, a mood
questionnaire, and one that asks directly: *"Have you fallen in the past 12 months?"* (from
`Determination_of_Freezing_and_Falls`).

We only keep a visit if that falls questionnaire was completed **at that visit** and **again about
a year later** — a matched "before/after" pair is what creates one usable training example. Other
assessments merged in at each visit come from:

| Assessment | Source CSV file |
|---|---|
| Falls / freezing history | `Determination_of_Freezing_and_Falls` |
| Motor exam (walking, tremor, rigidity) | `MDS-UPDRS_Part_III` |
| Memory / thinking test | `Montreal_Cognitive_Assessment__MoCA_` |
| Mood (depression) questionnaire | `Geriatric_Depression_Scale__Short_Version_` |
| Non-motor daily-living symptoms | `MDS-UPDRS_Part_I` |
| Motor complications | `MDS-UPDRS_Part_IV__Motor_Complications` |
| Medication (dopaminergic therapy start) | `Initiation_of_Dopaminergic_Therapy` |
| Autonomic symptoms (lightheadedness, fainting) | `SCOPA-AUT` |
| Weight/height (for BMI) | `Vital_Signs` |
| Mobility (patient-reported) | `Neuro_QoL__Lower_Extremity_Function__Mobility_` |
| Diagnosis details (tremor/rigidity at diagnosis) | `PD_Diagnosis_History` |
| Demographics (sex, race, birth date) | `Demographics` |
| Family history of PD | `Family_History` |
| Who is included in the study at all | `Participant_Status` |

## 2. The limitation we've found

Patients were followed by PPMI for 10–15 years with a doctor's exam recorded almost every year,
but **the falls questionnaire specifically is not asked at every visit** — often only every 1–2
years, on no fixed schedule.

**Why that matters:** to create one usable training example, the falls questionnaire needs to be
answered at a visit, *and* answered again roughly a year later (9–15 months, to allow for
real-world scheduling), so we can compare "before" to "after." If it skips a year, that gap can't
be used, even though the patient still had a real doctor's visit that year.

**A concrete example.** Say a patient saw a doctor every year for 8 years, but only answered the
falls questionnaire in Years 1, 3, 5, and 8:

| Year | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Real doctor visit | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Falls questionnaire answered | ✓ | | ✓ | | ✓ | | | ✓ |

Year 1 → Year 3 is a 2-year gap, Year 3 → Year 5 is another 2-year gap, and Year 5 → Year 8 is a
3-year gap — none of these are close enough to "a year apart" to count as a usable pair. Despite 8
real recorded visits, **this patient would contribute zero usable rows** to our dataset.

This pattern repeats across the whole cohort, which is why the average patient ends up
contributing only about **3 usable pairs**, regardless of whether they had 3 real visits or 15.
**This isn't a gap in PPMI's overall data collection** — patients really were seen regularly. It's
specific to how infrequently and unpredictably this one falls questionnaire is asked, combined
with our rule that a usable row needs two of them to line up about a year apart.

## 3. What we're considering changing

Three changes, all using data we already have access to, none of which fabricate information:

**a. Use every real visit as background context**, not only visits with a falls questionnaire. A
patient's other real exams from a visit without the falls question would still help the model
learn that patient's overall trend. We would never invent a falls answer — predictions are still
only ever checked against real, actually-reported answers.

**b. Fix "trend" calculations** so they reflect the true time between visits, instead of
accidentally spanning 1–2 skipped years whenever the falls questionnaire wasn't given at the visit
in between, even though the patient was seen sooner.

**c. Use PPMI Online's falls survey to fill in the outcome timeline.** PPMI has a separate,
web-based sub-study where patients self-report falls remotely. We downloaded it
(`History_of_falls__baseline` and `History_of_falls__surveillance`) and checked it directly:

- It's answered roughly **every 3 months** (confirmed: median 92 days between reports), for up to
  ~5 years per patient — far more often than the in-clinic version.
- The falls answer itself is essentially **never missing** (~99.98% complete), unlike the sparse
  in-clinic version.
- The catch: only about **1 in 4 of our current patients (258 of 927)** are also enrolled in PPMI
  Online. For that quarter of the cohort, it would raise usable fall-outcome touchpoints from a
  median of 3 to a median of 10 per patient — a real gain, but only for a subset, and it densifies
  the *fall outcome* only, not the clinical exam features.

## 4. Other data sources we're considering

If PPMI alone isn't enough, other Parkinson's studies we could potentially draw from:

| Dataset | What it is | Falls data | Consideration |
|---|---|---|---|
| **AMP-PD** | Combines PPMI with several other U.S. Parkinson's studies | Only a simpler, shared fall-frequency item common across all studies | More patients, but likely *less* detailed falls information than we already have |
| **PDBP** | A similar NIH-funded U.S. study | Dedicated falls questionnaire every 6–12 months (denser than PPMI's) | Includes patients with related-but-different diagnoses, not only classic Parkinson's; requires a formal data-access application |
| **LuxPARK** | A Parkinson's study based in Luxembourg | Falls tracked at each visit, plus an objective wearable sensor walking test | Adds an objective (not just self-reported) mobility measure; access requires directly contacting the study team |
| **Parkinson@Home** | A small wearable-sensor study | No multi-year fall tracking — recorded once or twice for about an hour | Not a good fit for year-ahead fall prediction; more suited to short, in-the-moment gait analysis |

## 5. Where we'd like clinical input

- Is it clinically reasonable to use a patient's **full visit history as background context**,
  including visits where the falls question wasn't asked, as long as we never fabricate an answer?
- Is it appropriate to use **PPMI Online's falls answers** (self-reported, same underlying
  question, different delivery method) to densify the outcome timeline for the patients enrolled
  in both the clinic and online sub-studies?
- Is it appropriate to **combine patients from different studies** with slightly different
  diagnostic criteria (e.g., PDBP includes related parkinsonism diagnoses, not just classic PD)?
- Given our outcome of interest (falls), which of the additional datasets above seems most
  clinically worthwhile to pursue first?
