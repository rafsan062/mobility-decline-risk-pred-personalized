import json
import glob
import os

nb_paths = [
    '../Pipeline/notebooks/05_Baseline_Models.ipynb',
    '../Pipeline/notebooks/06_Personalized_Linear_Model.ipynb',
    '../Pipeline/notebooks/07_Personalized_Explicit_NonLinear.ipynb',
    '../Pipeline/notebooks/08_Advanced_Interpretable_Personalization.ipynb'
]

results = {}

for nb_path in nb_paths:
    name = os.path.basename(nb_path)
    try:
        with open(nb_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        
        output_text = []
        for cell in nb.get('cells', []):
            if cell.get('cell_type') == 'code':
                for output in cell.get('outputs', []):
                    if output.get('output_type') == 'stream':
                        text = "".join(output.get('text', []))
                        if 'FINAL EVALUATION' in text or 'FINAL TEST SET' in text or 'EVALUATION ON TEST SET' in text or 'F1' in text:
                            output_text.append(text)
        
        results[name] = "\n".join(output_text)
    except Exception as e:
        results[name] = f"Error: {e}"

for name, res in results.items():
    print(f"================ {name} ================")
    print(res)
    print("\n\n")
