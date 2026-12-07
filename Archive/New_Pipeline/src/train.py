import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

def train_model(model, train_loader, epochs=10, lr=0.001, device='cpu', model_type='MLP'):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Class weights matching baseline: {0: 1, 1: 3, 2: 10}
    class_weights = torch.tensor([1.0, 3.0, 10.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-1)
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            
            if model_type == 'MLP':
                X, y, patno, visit, mask = batch
                X, y = X.to(device), y.to(device)
                
                outputs = model(X)
                loss = criterion(outputs, y)
                
            elif model_type in ['GRU', 'NME']:
                padded_seqs, padded_targets, lengths, patnos, visits, padded_masks = batch
                padded_seqs, padded_targets = padded_seqs.to(device), padded_targets.to(device)
                
                if model_type == 'NME':
                    patnos = patnos.to(device)
                    outputs = model(padded_seqs, patnos)
                else:
                    outputs = model(padded_seqs) 
                    
                outputs = outputs.view(-1, 3)
                targets = padded_targets.view(-1)
                
                loss = criterion(outputs, targets)

            if loss > 0:
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                
    return model

def predict_model(model, test_loader, device='cpu', model_type='MLP'):
    model.to(device)
    model.eval()
    
    all_preds = []
    all_scores = []
    all_targets = []
    all_patnos = []
    all_visits = []
    
    with torch.no_grad():
        for batch in test_loader:
            if model_type == 'MLP':
                X, y, patno, visit, mask = batch
                X = X.to(device)
                
                outputs = model(X)
                scores = torch.softmax(outputs, dim=-1).cpu().numpy()
                preds = np.argmax(scores, axis=-1)
                
                all_preds.extend(preds)
                all_scores.extend(scores)
                all_targets.extend(y.numpy())
                all_patnos.extend(patno.numpy())
                all_visits.extend(visit.numpy())
                
            elif model_type in ['GRU', 'NME']:
                padded_seqs, padded_targets, lengths, patnos, visits, padded_masks = batch
                padded_seqs = padded_seqs.to(device)
                
                if model_type == 'NME':
                    patnos_dev = patnos.to(device)
                    outputs = model(padded_seqs, patnos_dev)
                else:
                    outputs = model(padded_seqs)
                
                scores = torch.softmax(outputs, dim=-1).cpu().numpy()
                preds = np.argmax(scores, axis=-1)
                
                # Unpad
                for i in range(len(lengths)):
                    l = lengths[i].item()
                    all_preds.extend(preds[i, :l])
                    all_scores.extend(scores[i, :l])
                    all_targets.extend(padded_targets[i, :l].numpy())
                    all_patnos.extend(np.repeat(patnos[i].item(), l))
                    all_visits.extend(visits[i, :l].numpy())
                    
    return np.array(all_targets), np.array(all_preds), np.array(all_patnos), np.array(all_visits), np.array(all_scores)
