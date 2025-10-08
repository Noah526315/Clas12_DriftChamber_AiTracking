import torch
import torch.nn as nn
import lightning.pytorch as pl
import torchmetrics
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split


# --------- Model Backbone ----------
class NormalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(6, 20),
            nn.ReLU(),
            nn.Linear(20, 20),
            nn.ReLU(),
            nn.Linear(20, 20),
            nn.ReLU(),
            nn.Linear(20, 20),
            nn.ReLU(),
            nn.Linear(20, 3),
            nn.Sigmoid()  # outputs between 0 and 1 for each label
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.linear_relu_stack(x)

class IndexedSubset(Dataset):
    def __init__(self, subset):
        self.subset = subset
        self.indices = subset.indices      # these are the original indices

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        x, y = self.subset[idx]
        original_idx = self.indices[idx]   # map back to original TensorDataset index
        return x, y, original_idx


# --------- Lightning Model ----------
class LightningModel(pl.LightningModule):
    def __init__(self, model, learning_rate=2.5e-4): #
        super().__init__()
        self.save_hyperparameters(ignore=["model"])

        self.model = model
        self.learning_rate = learning_rate
        self.loss_function = nn.BCELoss()

        # Metrics (multilabel classification, 3 outputs)
        num_labels = 3
        self.accuracy = torchmetrics.classification.MultilabelAccuracy(num_labels=num_labels, threshold=0.5)
        self.f1 = torchmetrics.classification.MultilabelF1Score(num_labels=num_labels, threshold=0.5)
        self.precision = torchmetrics.classification.MultilabelPrecision(num_labels=num_labels, threshold=0.5)
        self.specificity = torchmetrics.classification.MultilabelSpecificity(num_labels=num_labels, threshold=0.5)
        self.mcc = torchmetrics.classification.MultilabelMatthewsCorrCoef(num_labels=num_labels, threshold=0.5)
        self.confusion = torchmetrics.classification.MultilabelConfusionMatrix(num_labels=num_labels, threshold=0.5)
        self.auroc = torchmetrics.classification.MultilabelAUROC(num_labels=num_labels)

        # Buffers for losses
        self.train_losses = []
        self.val_losses = []

        self.train_losses_history = []  # store epoch averages
        self.val_losses_history = []

        # Example input (useful for Lightning summary/graph export)
        self.example_input_array = torch.rand(1, 6)

        # self.confusion_matrix = None

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)

    # ---------- Training ----------
    def training_step(self, batch, batch_idx):
        x, y, _ = batch
        y_hat = self(x)
        loss = self.loss_function(y_hat, y)
        acc = self.accuracy(y_hat, y)

        self.train_losses.append(loss.detach())
        self.log("train_loss", loss, on_epoch=True, prog_bar=True)
        self.log("train_acc", acc, on_epoch=True, prog_bar=True)
        return loss

    def on_train_epoch_end(self):
        if self.train_losses:
            avg_loss = torch.stack(self.train_losses).mean()
            self.train_losses_history.append(avg_loss)
            self.log("epoch_avg_loss", avg_loss, prog_bar=True)
            self.train_losses.clear()

    # ---------- Validation ----------
    def validation_step(self, batch, batch_idx):
        x, y, _ = batch
        y_hat = self(x)
        val_loss = self.loss_function(y_hat, y)
        val_acc = self.accuracy(y_hat, y)

        self.val_losses.append(val_loss.detach())
        self.log("val_loss", val_loss, on_epoch=True, prog_bar=True)
        self.log("val_acc", val_acc, on_epoch=True, prog_bar=True)
        return val_loss

    def on_validation_epoch_end(self):
        if self.val_losses:
            avg_val_loss = torch.stack(self.val_losses).mean()
            self.val_losses_history.append(avg_val_loss)
            self.log("avg_val_loss", avg_val_loss, prog_bar=True)
            self.val_losses.clear()

    # ---------- Test ----------
    def test_step(self, batch, batch_idx):
        x, y, _ = batch
        y_hat = self(x)
        test_loss = self.loss_function(y_hat, y)
    
        # Convert probs → binary ints for metrics that require it
        preds = (y_hat > 0.5).int()
        target = y.int()

        # Compute confusion matrix and store it
        # self.confusion_matrix = self.confusion(y_hat, y)
    
        # Metrics
        self.log("test_loss", test_loss, on_epoch=True, prog_bar=True)
        self.log("test_acc", self.accuracy(y_hat, y), on_epoch=True, prog_bar=True)
        self.log("test_f1", self.f1(y_hat, y), on_epoch=True, prog_bar=True)
        self.log("test_precision", self.precision(y_hat, y), on_epoch=True, prog_bar=True)
        self.log("test_specificity", self.specificity(y_hat, y), on_epoch=True, prog_bar=True)
        self.log("test_matthews_corr", self.mcc(preds, target), on_epoch=True, prog_bar=True)
    
        # Confusion matrix (cannot be logged directly)
        confmat = self.confusion(preds, target)
        print("Confusion Matrix for batch {}:\n{}".format(batch_idx, confmat))
    
        return test_loss

    # ---------- Prediction ----------
    def predict_step(self, batch, batch_idx=None):
        x, _, _ = batch
        return self(x)
