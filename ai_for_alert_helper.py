import numpy as np
import torch
from torch import nn
import torchmetrics
import lightning.pytorch as pl
import pandas as pd
import lightning as L
import matplotlib

    
# --------- Model ----------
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
            nn.Sigmoid()  # Outputs between 0 and 1 for each class
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.linear_relu_stack(x)  # shape: [batch_size, 3]

class LightingModel(pl.LightningModule):
    def __init__(self, model, learning_rate=1e-3, threshold=0.2):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])
        self.learning_rate = learning_rate
        self.model = model
        self.accuracy = torchmetrics.classification.MultilabelAccuracy(num_labels=3, threshold=0.5)
        self.f1 = torchmetrics.classification.MultilabelF1Score(num_labels=3, threshold=0.5)
        self.precision = torchmetrics.classification.MultilabelPrecision(num_labels=3, threshold=0.5)
        self.specificity = torchmetrics.classification.MultilabelSpecificity(num_labels=3, threshold=0.5)
        self.mcc = torchmetrics.classification.MultilabelMatthewsCorrCoef(num_labels=3, threshold=0.5)
        self.confusion = torchmetrics.classification.MultilabelConfusionMatrix(num_labels=3, threshold=0.5)
        self.auroc = torchmetrics.classification.MultilabelAUROC(num_labels=3)

        #loss function, here binary cross entropy
        self.loss_function = nn.BCELoss()
        self.example_input_array = torch.rand(1, 6)
        # self.starter, self.ender = torch.cpu.Event(
        #     enable_timing=True
        # ), torch.cpu.Event(enable_timing=True)

        #to plot loss v epoch
        self.train_losses = []
        self.val_losses = []
    
    def training_step(self, batch, batch_idx):
      x, y = batch  # y should be one-hot encoded: [batch_size, 3]
      y_hat = self.model(x)
      loss = self.loss_function(y_hat, y)
      acc = self.accuracy(y_hat, y)
  
      self.log("train_loss", loss, on_epoch=True, prog_bar=True)
      self.log("train_acc", acc, on_epoch=True, prog_bar=True)
      return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)

    def test_step(self, batch, batch_idx):
        # this is the test loop
        x, y = batch
        y_hat = self.model(x)
        test_loss = self.loss_function(y_hat, torch.transpose(y.unsqueeze(0), 0, 1))
        test_acc = self.accuracy(
            y_hat,y
        )
        f1 = self.F1Score(
            y_hat,y
        )
        prec = self.precision(
            y_hat,y
        )
        spec = self.specificity(
            y_hat,y
        )
        mat = self.Matthews(
            y_hat,y
        )

        self.log(
            "test_loss",
            test_loss,
            on_epoch=True,
            logger=True,
            on_step=False,
            prog_bar=True,
        )
        self.log(
            "test_acc",
            test_acc,
            on_epoch=True,
            logger=True,
            on_step=False,
            prog_bar=True,
        )
        self.log(
            "test_f1", f1, on_epoch=True, logger=True, on_step=False, prog_bar=True
        )
        self.log(
            "test_precision",
            prec,
            on_epoch=True,
            logger=True,
            on_step=False,
            prog_bar=True,
        )
        self.log(
            "test_specificity",
            spec,
            on_epoch=True,
            logger=True,
            on_step=False,
            prog_bar=True,
        )
        self.log(
            "test_matthews_correlation",
            mat,
            on_epoch=True,
            logger=True,
            on_step=False,
            prog_bar=True,
        )

        self.val_step_outputs.extend(y_hat)
        self.val_step_targets.extend(y)

        return test_loss

    def validation_step(self, batch, batch_idx):
        # this is the validation loop
        x, y = batch
        y_hat = self.model(x)
        val_loss = self.loss_function(y_hat, y)
        val_acc = self.accuracy(
            y_hat,y
        )

        self.log("val_loss", val_loss, on_epoch=True, prog_bar=True)
        self.log(
            "val_acc", val_acc, on_epoch=True, logger=True, on_step=False, prog_bar=True
        )

        return val_loss
    
    def training_epoch_end(self, outputs):
      avg_loss = torch.stack([x['loss'] for x in outputs]).mean()
      self.train_losses.append(avg_loss.item())

    def on_test_epoch_end(self):
        val_all_outputs = torch.Tensor(self.val_step_outputs)
        val_all_targets = torch.Tensor(self.val_step_targets)

        self.ConfusionMatrix.update(
            val_all_outputs.to(self.device), val_all_targets.to(self.device)
        )
        self.ROC_curve.update(val_all_outputs, val_all_targets.to(torch.int64))
        self.AUROC.update(val_all_outputs, val_all_targets.to(torch.int64))

        self.val_step_outputs.clear()
        self.val_step_targets.clear()

    def validation_epoch_end(self, outputs):
      avg_val_loss = torch.stack([x["val_loss"] for x in outputs]).mean()
      self.val_losses.append(avg_val_loss.item())

    def predict_step(self, batch, batch_idx=None):
      x, _ = batch
      return self.model(x)  # shape: [batch_size, 3]

    def forward(self, x):
        return self.model(x)

