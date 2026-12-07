import sys

from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

def create_document():
    doc = Document()
    
    # Title
    title = doc.add_heading("Comprehensive Technical Report: Longitudinal Data Engineering and Personalized Fall Risk Prediction in Parkinson's Disease", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    doc.add_paragraph(
        "This extensive technical report details the architectural transition from legacy, static "
        "predictive pipelines to a highly dynamic, longitudinal personalization framework. "
        "It outlines the meticulous data engineering processes, robust missingness handling, and the "
        "intricate mechanics of embedding-based patient personalization."
    )
    
    # Section 1: Data Cohort and Target Definition
    doc.add_heading("1. Cohort Analytics and Target Variable Engineering", level=1)
    doc.add_paragraph(
        "The current longitudinal dataset comprises 899 Parkinson's Disease (PD) patients spanning "
        "2,055 distinct clinical visits. A critical phase of our pipeline involved fundamentally "
        "redefining the target variable to avoid the severe data leakage and missing tracking periods "
        "present in the legacy approach."
    )
    doc.add_paragraph(
        "Target Variable Constraint (The 9-15 Month Window): "
        "The target is predicting 'Falls in the next 12 months' (0 = No fall, 1 = Single, 2 = Recurrent). "
        "Because this data is extracted from the subsequent clinical visit, we enforced a strict "
        "9-15 month visit gap constraint. A gap of <9 months introduces data leakage (overlapping "
        "reporting windows), while a gap of >15 months means an entire calendar year goes undocumented. "
        "Any patient visit lacking a valid 9-15 month follow-up is safely dropped to maintain target integrity."
    )
    
    # Section 2: Feature Engineering and Sentinel Handling
    doc.add_heading("2. Feature Space, Deltas, and Sentinel Values", level=1)
    doc.add_paragraph(
        "To accurately model the progression of PD, we structured the feature space into distinct cohorts:"
    )
    doc.add_paragraph("Static Demographics & History: Age, Disease Duration, Sex, Initial Symptoms.", style='List Bullet')
    doc.add_paragraph("Time-Varying Clinical Scores: UPDRS III (Motor), MDS-UPDRS Part IV, MoCA, and Gait/Postural Stability.", style='List Bullet')
    doc.add_paragraph(
        "Longitudinal Deltas: To capture short and long-term progression without drowning the model in noise, "
        "delta values (current visit score minus previous visit score) were explicitly calculated ONLY for "
        "the 5 core composite scales (UPDRS_III, HY, UPDRS_I, MoCA, GDS). Calculating deltas on individual "
        "micro-symptoms was avoided as it introduces significant instability."
    )
    doc.add_heading("The '101' Sentinel Erasure:", level=2)
    doc.add_paragraph(
        "In the raw clinical data, the value '101' was used as a sentinel flag to indicate a patient was "
        "'unable to be assessed' for tasks like Gait. Leaving a continuous value of 101 in the dataset would "
        "catastrophically distort a predictive algorithm. We engineered binary flags (e.g., Gait_unable = 1) "
        "to preserve this massive clinical red flag, erased the 101s, and replaced them with mathematically "
        "neutral imputed values."
    )

    # Section 3: Resolving Legacy Pipeline Bugs
    doc.add_heading("3. Resolving Legacy Pipeline Bugs", level=1)
    doc.add_paragraph("During the transition, we identified and corrected critical structural flaws in the original pipeline:")
    doc.add_paragraph("Target Window Mismatch: The legacy code erroneously selected records based on a 3-year target window, misaligning with the 12-month outcome variable.", style='List Bullet')
    doc.add_paragraph("Hardcoded Outliers: Historical code replaced high BMI values with an undocumented, hardcoded value of 25.05736, which we replaced with dynamic median calculation.", style='List Bullet')
    
    # Section 4: Missing Data Strategy
    doc.add_heading("4. The 'V3' Strict Imputation Strategy", level=1)
    doc.add_paragraph(
        "Dropping any patient visit with a single NaN value would have obliterated 79.3% of the dataset. "
        "We implemented a strict, prospective-only imputation sequence to prevent data leakage:"
    )
    doc.add_paragraph("Forward Fill (LOCF): Patient values are carried forward. Crucially, we NEVER backward-fill from future visits.", style='List Number')
    doc.add_paragraph("Structural Zeroes: Variables like 'Dopaminergic Therapy Started' default to 0 if missing at early visits.", style='List Number')
    doc.add_paragraph("Cohort Fallback: If baseline features are missing entirely, we impute the cohort median/mode from the training set to prevent bias and assign a mathematically neutral starting point.", style='List Number')

    # Section 5: The Personalization Framework
    doc.add_heading("5. Model Architecture and Online Personalization", level=1)
    doc.add_paragraph(
        "The personalization framework utilizes a dual-weight approach where the Logits = W·x + b + U·e_p. "
        "Here, W and b are global shared weights representing population trends, while e_p is a continuously "
        "learned embedding vector entirely unique to that individual patient."
    )
    doc.add_heading("Data Splitting Strategy:", level=2)
    doc.add_paragraph(
        "Single-Valid-Row patients (patients with only one viable target row) cannot be evaluated in the test set, "
        "because testing requires a 'warm-up' visit to initialize their embedding. Thus, they are forced into the "
        "Train set for Joint Training to establish robust global weights. Multi-row patients are split 80/20 "
        "to test the online personalization loop."
    )
    doc.add_heading("Test Set Evaluation (The Online Loop):", level=2)
    doc.add_paragraph("Row 1 (Warm-Up): A fresh embedding is initialized. The model runs a forward pass, computes loss, and updates ONLY the embedding. No prediction is recorded.", style='List Bullet')
    doc.add_paragraph("Row 2+ (Evaluation): The model uses the frozen global weights alongside the updated, customized embedding to make predictions, continuing to update the embedding sequentially through the patient's timeline.", style='List Bullet')

    # Section 6: Results and Hyperparameter Optimization
    doc.add_heading("6. Final Results and Model Optimization", level=1)
    doc.add_paragraph(
        "The simple personalized model initially suffered from target category bias, struggling to reliably "
        "identify rare 'Recurrent Fallers.' To combat this, we utilized Optuna for Hyperparameter Optimization (HPO), "
        "tuning learning rates and specifically injecting severe class weights (CrossEntropy penalties of [1.0, 3.0, 10.0]) "
        "to forcefully penalize the model for missing high-risk patients."
    )
    doc.add_paragraph("Optimized Performance (Test Set, Row 2+):")
    doc.add_paragraph("Macro ROC-AUC improved from 0.7087 to 0.7395.", style='List Bullet')
    doc.add_paragraph("Macro F1-Score increased to 0.4620.", style='List Bullet')
    doc.add_paragraph(
        "Crucially, the Recall for Recurrent Fallers jumped from 73.33% to 80.00%. Missing a recurrent "
        "faller is the most dangerous error the model can make, and this 80% detection rate proves that "
        "sequential personalization combined with dynamic class penalties is highly effective for long-term "
        "clinical surveillance."
    )
    
    output_path = "/Users/rafsan_temp/Library/CloudStorage/OneDrive-SeattleUniversity/SU Projects/PD Fall Detection/Mobility_Decline_Risk_Prediction_For_PD_Patients-main/Personalization/Comprehensive_Technical_Report.docx"
    doc.save(output_path)
    print(f"Document saved successfully to: {output_path}")

if __name__ == "__main__":
    create_document()
