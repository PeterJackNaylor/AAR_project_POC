
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from unet_model import load_model
from sklearn.metrics import f1_score
from tqdm import trange

def training(data_fn, param, pth_name, npz_name, device):
    dataloader_train, dataloader_validation = data_fn

    resnet = load_model('unet', device)
    
    criterion = nn.CrossEntropyLoss(weight=None, reduction='mean') # combines sigmoid + binary cross entropy
    optimizer = optim.Adam(resnet.parameters(), lr=param["LR"])

    n_epochs = param["N_EPOCHS"]  # number of times the model sees the entire dataset (adjust for real training)
    resnet.train() # set model to training mode (enables dropout, batchnorm updates, etc.)

    # Compute total iterations per epoch
    num_batches = len(dataloader_train)
    print(f"Total iterations per epoch: {num_batches}")
    scores = []
    best_score = np.inf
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
            if score < best_score:
                best_score = score
                torch.save(resnet.state_dict(), pth_name)
                print(f" Model saved to {pth_name} at epoch {epoch}, iteration {i}.")
        # text = f"Iterations [{epoch + 1}/{n_epochs + 1}] \n"
        # text += f"   Training: {running_loss} \n"
        # text += f"   validation: {best_score}"
        # iterator.set_description(text)
    return best_score, resnet

def evaluate(model, dataloader, device):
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
    print("REMOVE RANDOM when it works")
    score = np.random.rand()  # Placeholder for actual score computation
    #score = f1_score(y_true_cat, y_pred_labels)
    return score


