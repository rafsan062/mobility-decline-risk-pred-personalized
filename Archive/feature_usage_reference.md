# Feature Usage Reference (By Source CSV)

Purpose: map **features used in `Model_Development.ipynb`** to their source CSVs, and list **all available features** in those same files.

Notation:
- `USED_FINAL`: used in final modeling feature/target selection.
- `USED_EXTRACTED`: extracted/engineered in notebook but not retained in final model input.

---

## 1) `MDS-UPDRS_Part_I_26Jan2026.csv` (Rater)

### Used in `Model_Development.ipynb`
- `NP1RTOT` — MDS-UPDRS Part I (Rater Completed) Total Score (`USED_FINAL`)

### All available feature columns in this CSV
- `NP1COG`, `NP1HALL`, `NP1DPRS`, `NP1ANXS`, `NP1APAT`, `NP1DDS`, `NP1RTOT`

(Metadata columns excluded from the list: `REC_ID`, `PATNO`, `EVENT_ID`, `PAG_NAME`, `INFODT`, `NUPSOURC`, `ORIG_ENTRY`, `LAST_UPDATE`)

---

## 2) `MDS-UPDRS_Part_I_Patient_Questionnaire_26Jan2026.csv`

### Used in `Model_Development.ipynb`
- `NP1SLPD` — Daytime sleepiness (`USED_FINAL`)
- `NP1URIN` — Urinary problems (`USED_FINAL`)

### All available feature columns in this CSV
- `NP1SLPN`, `NP1SLPD`, `NP1PAIN`, `NP1URIN`, `NP1CNST`, `NP1LTHD`, `NP1FATG`, `NP1PTOT`

(Metadata excluded: `REC_ID`, `PATNO`, `EVENT_ID`, `PAG_NAME`, `INFODT`, `NUPSOURC`, `ORIG_ENTRY`, `LAST_UPDATE`)

---

## 3) `MDS-UPDRS_Part_III_26Jan2026.csv`

### Used in `Model_Development.ipynb`
- `NP3GAIT` — 3.10 Gait (`USED_FINAL`)
- `NP3PSTBL` — 3.12 Postural stability (`USED_FINAL`)
- `NHY` — 3.21 Hoehn and Yahr stage (`USED_FINAL`)
- `NP3TOT` — MDS-UPDRS Part III Total Score (`USED_EXTRACTED`)

### All available feature columns in this CSV
- Exam/treatment context: `PDTRTMNT`, `PDSTATE`, `HRPOSTMED`, `HRDBSON`, `HRDBSOFF`, `PDMEDYN`, `DBSYN`, `ONOFFORDER`, `OFFEXAM`, `OFFNORSN`, `DBSOFFYN`, `DBSOFFTM`, `ONEXAM`, `ONNORSN`, `HIFUYN`, `DBSONYN`, `DBSONTM`, `PDMEDDT`, `PDMEDTM`, `EXAMDT`, `EXAMTM`
- Motor symptom items: `NP3SPCH`, `NP3FACXP`, `NP3RIGN`, `NP3RIGRU`, `NP3RIGLU`, `NP3RIGRL`, `NP3RIGLL`, `NP3FTAPR`, `NP3FTAPL`, `NP3HMOVR`, `NP3HMOVL`, `NP3PRSPR`, `NP3PRSPL`, `NP3TTAPR`, `NP3TTAPL`, `NP3LGAGR`, `NP3LGAGL`, `NP3RISNG`, `NP3GAIT`, `NP3FRZGT`, `NP3PSTBL`, `NP3POSTR`, `NP3BRADY`, `NP3PTRMR`, `NP3PTRML`, `NP3KTRMR`, `NP3KTRML`, `NP3RTARU`, `NP3RTALU`, `NP3RTARL`, `NP3RTALL`, `NP3RTALJ`, `NP3RTCON`
- Totals/overall: `NP3TOT`, `DYSKPRES`, `DYSKIRAT`, `NHY`

(Metadata excluded: `REC_ID`, `PATNO`, `EVENT_ID`, `PAG_NAME`, `INFODT`, `ORIG_ENTRY`, `LAST_UPDATE`)

---

## 4) `MDS-UPDRS_Part_IV__Motor_Complications_22Oct2025.csv`

### Used in `Model_Development.ipynb`
- `NP4TOT` — MDS-UPDRS Part IV Total Score (`USED_FINAL`)

### All available feature columns in this CSV
- `NP4WDYSK`, `NP4WDYSKDEN`, `NP4WDYSKNUM`, `NP4WDYSKPCT`, `NP4DYSKI`, `NP4OFF`, `NP4OFFDEN`, `NP4OFFNUM`, `NP4OFFPCT`, `NP4FLCTI`, `NP4FLCTX`, `NP4DYSTN`, `NP4DYSTNDEN`, `NP4DYSTNNUM`, `NP4DYSTNPCT`, `NP4TOT`

(Metadata excluded: `REC_ID`, `PATNO`, `EVENT_ID`, `PAG_NAME`, `INFODT`, `ORIG_ENTRY`, `LAST_UPDATE`)

---

## 5) `Determination_of_Freezing_and_Falls_22Oct2025.csv` (`target_data`)

### Used in `Model_Development.ipynb`
- `FLNFR12M` — Falls not related to freezing, past 12 months (`USED_FINAL`, primary target)
- `FRZGT12M` — Freezing of gait, past 12 months (`USED_FINAL`, predictor)
- `INJFRHIP`, `INJFRUE`, `INJFRSKL`, `INJFROTH`, `HINJNOLC`, `HINJLOC2`, `INJSTCH`, `INJOTH`, `FLLDRVIS`, `FLLERVIS`, `FLLHOSP`, `FLLSURG`, `FLLINST` (`USED_EXTRACTED`, then dropped before final model)

### All available feature columns in this CSV
- Core fall/freezing status: `FRZGT1W`, `FLNFR1W`, `FRZGT12M`, `FLNFR12M`
- Injury consequence fields: `INJFRHIP`, `INJFRUE`, `INJFRSKL`, `INJFROTH`, `HINJNOLC`, `HINJLOC2`, `INJSTCH`, `INJOTH`
- Healthcare consequence fields: `FLLDRVIS`, `FLLERVIS`, `FLLHOSP`, `FLLSURG`, `FLLINST`
- Reporting context: `PTCGBOTH`

(Metadata excluded: `REC_ID`, `PATNO`, `EVENT_ID`, `PAG_NAME`, `INFODT`, `ORIG_ENTRY`, `LAST_UPDATE`)

---

## 6) `PD_Diagnosis_History_22Oct2025.csv` (`dx_history`)

### Used in `Model_Development.ipynb`
- `PDDXDT` — PD diagnosis date (`USED_EXTRACTED`; used to derive `No_of_years`)
- `DXTREMOR` — resting tremor at diagnosis (`USED_EXTRACTED`)
- `DXRIGID` — rigidity at diagnosis (`USED_FINAL`)
- `DXBRADY` — bradykinesia at diagnosis (`USED_EXTRACTED`)
- `DXOTHSX` — postural instability/other symptom at diagnosis (`USED_FINAL`)
- `DOMSIDE` — side predominantly affected at onset (`USED_EXTRACTED`)

### All available feature columns in this CSV
- `SXDT`, `PDDXDT`, `DXTREMOR`, `DXRIGID`, `DXBRADY`, `DXPOSINS`, `DXOTHSX`, `DOMSIDE`

(Metadata excluded: `REC_ID`, `PATNO`, `EVENT_ID`, `PAG_NAME`, `INFODT`, `ORIG_ENTRY`, `LAST_UPDATE`)

---

## Notes
- The file tracks both **extracted** and **final retained** usage because `Model_Development.ipynb` engineered more variables than were ultimately passed into the final model feature list.
- Some potential predictors are intentionally excluded in final modeling to reduce leakage (especially post-fall consequence variables from the falls file).
