import pandas as pd
import os
import pickle


def mistrust_prediction_mimic3_fn(root, **kwargs):
    """
    Task function for predicting Medical Mistrust (Noncompliance) from MIMIC-III data.

    This task defines a binary classification problem:
    - Input: Clinical notes and chart events (restraints, family meetings).
    - Output: Binary label (1 = Documented Noncompliance/Mistrust, 0 = Compliant).

    The label is derived from nursing notes containing keywords such as:
    'non-compliant', 'refused', 'against medical advice', 'uncooperative'.

    Args:
        root: str, the root directory of the MIMIC-III dataset.

    Returns:
        samples: a list of samples, where each sample is a dict containing:
            - 'visit_id': str, the visit ID (HADM_ID).
            - 'patient_id': str, the patient ID (SUBJECT_ID).
            - 'conditions': list, diagnosis codes (ICD9).
            - 'procedures': list, procedure codes (ICD9).
            - 'label': int, 1 for mistrust, 0 for compliance.
    """

    # Define Mistrust Keywords
    NONCOMPLIANCE_KEYWORDS = [
        'non-compliant', 'non compliant', 'noncompliance',
        'refused', 'refuses', 'refusing',
        'against medical advice', ' ama ', 'uncooperative'
    ]

    # Load necessary tables
    # Note: PyHealth usually handles the raw loading, but for a task function,
    # we define the logic to process the raw CSVs into samples.

    admissions_csv = os.path.join(root, 'ADMISSIONS.csv.gz')
    notes_csv = os.path.join(root, 'NOTEEVENTS.csv.gz')

    print(f"Loading data from {root}...")
    admissions = pd.read_csv(admissions_csv, compression='gzip')

    # Filter for valid admissions
    # (In a full implementation, you might filter for EOL cohort here)
    admissions = admissions[['SUBJECT_ID', 'HADM_ID', 'HOSPITAL_EXPIRE_FLAG']].dropna()

    # Load Notes (Processing in chunks recommended for full dataset,
    # but strictly filtering for this task demo)
    print("Scanning notes for labels...")

    # For efficiency in this script, we scan relevant columns
    # In a real PyHealth PR, we might use their existing loading utilities.
    # Here we demonstrate the logic explicitly.

    try:
        notes = pd.read_csv(notes_csv, compression='gzip', usecols=['HADM_ID', 'TEXT', 'CATEGORY'])
    except ValueError:
        # Fallback if uncompressed
        notes = pd.read_csv(os.path.join(root, 'NOTEEVENTS.csv'), usecols=['HADM_ID', 'TEXT', 'CATEGORY'])

    # Filter for Nursing notes where these behaviors are usually documented
    notes = notes[notes['CATEGORY'].isin(['Nursing', 'Nursing/other', 'Physician'])]

    # Create Labels
    hadm_labels = {}

    for _, row in notes.iterrows():
        hadm_id = row['HADM_ID']
        text = str(row['TEXT']).lower()

        if pd.isna(hadm_id):
            continue

        # Default to 0
        if hadm_id not in hadm_labels:
            hadm_labels[hadm_id] = 0

        # If we find a keyword, flip to 1
        if hadm_labels[hadm_id] == 0:
            for k in NONCOMPLIANCE_KEYWORDS:
                if k in text:
                    hadm_labels[hadm_id] = 1
                    break

    samples = []
    for _, row in admissions.iterrows():
        hadm_id = row['HADM_ID']
        subject_id = row['SUBJECT_ID']

        # Only include patients where we found note data
        if hadm_id in hadm_labels:
            samples.append({
                'visit_id': str(hadm_id),
                'patient_id': str(subject_id),
                'label': hadm_labels[hadm_id]
            })

    print(f"Generated {len(samples)} samples for Mistrust Prediction task.")
    return samples


if __name__ == "__main__":
    # Test the function (Point this to your actual data folder to verify it works)
    # root_dir = "mimic3_data"
    # data = mistrust_prediction_mimic3_fn(root_dir)
    # print(data[:5])
    pass