
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from unet_model import load_model
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, confusion_matrix
from tqdm import trange

def training(data_fn, param, pth_name, npz_name, device):
    dataloader_train, dataloader_validation = data_fn()
    y_neg = dataloader_train.dataset.y_tensor[:,0].sum()
    y_pos = dataloader_train.dataset.y_tensor[:,1].sum()
    weight = torch.tensor([1, y_neg / y_pos], device=device)
    resnet = load_model('unet', device, dataloader_train)
    
    criterion = nn.CrossEntropyLoss(weight=weight, reduction='mean') # combines sigmoid + binary cross entropy
    optimizer = optim.Adam(resnet.parameters(), lr=param["LR"])

    n_epochs = param["N_EPOCHS"]  # number of times the model sees the entire dataset (adjust for real training)
    resnet.train() # set model to training mode (enables dropout, batchnorm updates, etc.)

    # Compute total iterations per epoch
    num_batches = len(dataloader_train)
    print(f"Total iterations per epoch: {num_batches}")
    scores = []
    best_score = -1
    iterator = trange(n_epochs)
    for epoch in iterator:
        running_loss = 0.0 # keeps track of total loss over the epoch
        # Loop over all batches from the dataloader
        for i, (inputs, targets) in enumerate(dataloader_train):
            inputs = inputs.to(device)   # (batch, 3)
            targets = targets.to(device) # (batch,)
            optimizer.zero_grad()
            outputs = resnet(inputs) 
            loss = criterion(outputs["out"], targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        running_loss /= num_batches
        # Print average loss for the epoch
        if i % param["SAVE_EVERY"] == 0:
            score = evaluate(resnet, dataloader_validation, device)
            scores.append(score)
            if score > best_score:
                best_score = score
                torch.save(resnet.state_dict(), pth_name)
                print(f" Model saved to {pth_name} at epoch {epoch}, iteration {i}.")

    # resnet.load_state_dict(torch.load(pth_name, weights_only=False))
    return best_score, resnet

def evaluate(model, dataloader, device, report=False):
    # Switch model to evaluation mode
    model.eval()

    # Initialize storage for prediction and labels
    y_pred = []
    y_true = []

    # Layer that converts any vector of values into a probability
    m = nn.Softmax(dim=1)

    with torch.no_grad(): # Disable gradient computation for faster inference
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)['out']
            outputs = m(outputs)
            y_pred.append(outputs.cpu())
            y_true.append(targets.cpu())

    y_pred_cat = torch.cat(y_pred)
    y_true_cat = torch.cat(y_true)

    y_pred_cat = y_pred_cat[:,1,:,:]
    y_true_cat = y_true_cat[:,1,:,:] 

    y_pred_cat = y_pred_cat.flatten()
    y_true_cat = y_true_cat.flatten()

    y_pred_labels = (y_pred_cat >= 0.5).int()
    # score = np.random.rand()  # Placeholder for actual score computation
    f1 = f1_score(y_true_cat, y_pred_labels)
    if report:
        accuracy = accuracy_score(y_true_cat, y_pred_labels)
        precision = precision_score(y_true_cat, y_pred_labels)
        recall = recall_score(y_true_cat, y_pred_labels)
        cm = confusion_matrix(y_true_cat, y_pred_labels)
        return f1, accuracy, precision, recall, cm

    return f1



