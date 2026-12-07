import argparse
import pandas as pd
import numpy as np
import torch
from src.data_loader import get_dataloaders
from src.models import MLP, GRU, NME
from src.train import train_model, predict_model
from src.evaluate import evaluate_model
from sklearn.ensemble import ExtraTreesClassifier

def run():
    parser = argparse.ArgumentParser(description='Run Fall Detection Experiment')
    parser.add_argument('--model', type=str, default='ExtraTrees', choices=['ExtraTrees', 'MLP', 'GRU', 'NME'])
    parser.add_argument('--features', type=str, default='49_extended', choices=['baseline', '49_extended'])
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--embed_dim', type=int, default=16)
    parser.add_argument('--data_path', type=str, default='data/Longitudinal_Final_Data_V3_clean.csv')
    
    args = parser.parse_args()
    
    print(f"Loading data from {args.data_path}")
    df = pd.read_csv(args.data_path)
    
    # We will use batch size matching train_df size for sklearn, or a large one
    batch_size = 32 if args.model != 'ExtraTrees' else 10000
    
    print(f"Preparing DataLoaders (Feature Set: {args.features})")
    train_loader, test_loader, preprocessor, le_patno, train_data, test_data, train_df, test_df = get_dataloaders(
        df, model_type=args.model, feature_set=args.features, batch_size=batch_size
    )
    
    if args.model == 'ExtraTrees':
        print("Training ExtraTrees Baseline...")
        clf = ExtraTreesClassifier(n_estimators=500, min_samples_leaf=5, max_depth=None, 
                                   class_weight={0: 1, 1: 3, 2: 10}, random_state=42)
                                   
        X_train, y_train, patno_train, visit_train = train_data
        X_test, y_test, patno_test, visit_test = test_data
        
        clf.fit(X_train, y_train)
        
        y_pred = clf.predict(X_test)
        y_score = clf.predict_proba(X_test)
        
        # Need original PATNO for evaluation consistency
        orig_patno_test = le_patno.inverse_transform(patno_test)
        evaluate_model(y_test, y_pred, orig_patno_test, visit_test, y_score)
        
    else:
        print(f"Training Deep Learning Model: {args.model}")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Determine input dim from one batch
        sample_batch = next(iter(train_loader))
        input_dim = sample_batch[0].shape[-1]
        
        if args.model == 'MLP':
            model = MLP(input_dim=input_dim)
        elif args.model == 'GRU':
            model = GRU(input_dim=input_dim)
        elif args.model == 'NME':
            num_patients = len(le_patno.classes_)
            model = NME(input_dim=input_dim, embed_dim=args.embed_dim, num_patients=num_patients)
            
        model = train_model(model, train_loader, epochs=args.epochs, device=device, model_type=args.model)
        
        print("Evaluating Model...")
        y_true, y_pred, patno_enc, visit, y_score = predict_model(model, test_loader, device=device, model_type=args.model)
        
        orig_patno_test = le_patno.inverse_transform(patno_enc)
        evaluate_model(y_true, y_pred, orig_patno_test, visit, y_score)

if __name__ == '__main__':
    run()
