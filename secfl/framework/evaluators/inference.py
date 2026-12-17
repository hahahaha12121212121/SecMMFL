import torch

@torch.no_grad()
def predict(model, split, batch_size=256):
    model.eval()
    x, y = split
    logits = torch.cat([model({k: v[i:i+batch_size] for k, v in x.items()})
                        for i in range(0, len(y), batch_size)])
    return logits
