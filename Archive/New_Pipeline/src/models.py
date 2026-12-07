import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, x):
        return self.net(x)

class GRU(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=3, num_layers=1):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.3 if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x, lengths=None):
        out, _ = self.gru(x)
        return self.fc(out) 

class NME(nn.Module):
    def __init__(self, input_dim, embed_dim=16, hidden_dim=64, num_classes=3, num_patients=1000):
        super().__init__()
        self.patient_embed = nn.Embedding(num_patients, embed_dim)
        
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim + embed_dim, num_classes)
        
    def forward(self, x, patient_ids, lengths=None):
        out, _ = self.gru(x)
        
        p_emb = self.patient_embed(patient_ids) 
        p_emb = p_emb.unsqueeze(1).expand(-1, out.size(1), -1) 
        
        combined = torch.cat([out, p_emb], dim=-1)
        return self.fc(combined)
