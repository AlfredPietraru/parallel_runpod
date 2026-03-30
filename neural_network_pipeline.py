import os
import torch
from torch import nn
from torch.utils.data import DataLoader
import torch.optim as optim
from torchvision import datasets, transforms
import torch.nn.functional as F
import numpy as np
import threading
import time
from enum import Enum
from pydantic import BaseModel
from fastapi import FastAPI
from typing import Literal, Any
import uvicorn 


def set_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.conv3 = nn.Conv2d(16, 32, kernel_size=5)

        self.pool = nn.MaxPool2d(2, 2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((5, 5))

        self.fc1 = nn.Linear(32 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 10)

    def forward(self, x: torch.Tensor):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))

        x = self.adaptive_pool(x)
        x = x.reshape(x.shape[0], -1)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
    
def compute_accuracy(outputs: torch.Tensor, labels: torch.Tensor) -> tuple[float, int]:
    preds = outputs.argmax(dim=1)
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    return correct, total
    
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    stop_event : threading.Event
):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, labels in loader:
        if stop_event.is_set():
            return 0, 0
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size

        correct, count = compute_accuracy(outputs, labels)
        total_correct += correct
        total_samples += count

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples

    return avg_loss, avg_acc


def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    stop_event : threading.Event
):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, labels in loader:
            if stop_event.is_set():
                return 0, 0
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size

            correct, count = compute_accuracy(outputs, labels)
            total_correct += correct
            total_samples += count

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples

    return avg_loss, avg_acc


class PipelineState(BaseModel):
    state : Literal["running", "idle"] = "idle"
    current_epoch : int = 0
    cfg : dict[str, Any] = {} 
    train_loss_list : list[float] = []
    train_acc_list  : list[float] = []
    val_loss_list   : list[float] = []
    val_acc_list    : list[float] = [] 

    def update_epoch_metrics(self, t_loss : float, t_acc : float, val_loss : float, val_acc : float, epoch : int):
        self.train_loss_list.append(t_loss)
        self.train_acc_list.append(t_acc)
        self.val_loss_list.append(val_loss)
        self.val_acc_list.append(val_acc)
        self.current_epoch = epoch


def main(pipeline_state : PipelineState, 
         stop_event : threading.Event, is_running: threading.Event, lock : threading.Lock):
    is_running.set()
    cfg = pipeline_state.cfg
    set_seed(cfg["seed"])
    data_dir = "imagenette2-160"
    transform = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_dataset = datasets.ImageFolder(root=f"{data_dir}/train", transform=transform)
    val_dataset = datasets.ImageFolder(root=f"{data_dir}/val", transform=transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=2,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=2,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = Net().to(device)

    criterion = nn.CrossEntropyLoss()

    if cfg["optimizer"] == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=cfg["lr"],
            momentum=cfg["momentum"],
        )
    else:
        optimizer = optim.SGD(
            model.parameters(),
            lr=cfg["lr"],
            momentum=cfg["momentum"],
        )

    for epoch in range(cfg["epochs"]):
        if stop_event.is_set():
            is_running.clear()
            return
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            stop_event=stop_event,
        )
        if stop_event.is_set():
            is_running.clear()
            return

        val_loss, val_acc = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            stop_event=stop_event
        )
        if stop_event.is_set():
            is_running.clear()
            return

        print(
            f"Epoch [{epoch + 1}/{cfg['epochs']}] | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )
        with lock:
            pipeline_state.update_epoch_metrics(train_loss, train_acc, val_loss, val_acc, epoch + 1)
    print("The run is complete...")
    is_running.clear()


class PipelineHandler:
    def __init__(self, cfg : dict = {}):
        self.running_thread = None
        self.pipeline_state = PipelineState(cfg=cfg)
        self.is_running = threading.Event()
        self.is_stopped = threading.Event()
        self.lock = threading.Lock()


    def get_pipeline_state(self) -> PipelineState:
        with self.lock:
            return self.pipeline_state.model_copy(update={
                "state": "running" if self.is_running.is_set() else "idle"},
                deep=True,
            )
         
    def start_pipeline(self, cfg) -> str:
        self.pipeline_state = self.get_pipeline_state()
        if self.pipeline_state.state == "idle":
            self.pipeline_state = PipelineState(cfg=cfg)
            self.running_thread = threading.Thread(target=main, 
                    args=(
                        self.pipeline_state,
                        self.is_stopped,
                        self.is_running
                    ))
            self.running_thread.start()
            return "pipeline started succesfully."
        else:
            return "pipeline is already initialised..."

    def stop_pipeline(self):
        self.pipeline_state = self.get_pipeline_state()
        if self.pipeline_state.state == "idle":
            return "There is no thread to run..."
        else:
            self.is_stopped.set()
            if self.running_thread is not None:
                self.running_thread.join()
            self.running_thread = None
            self.is_stopped.clear()
        return "Pipeline Succesfully Stopped..."


def create_app():
    app = FastAPI()
    pipeline_handler = PipelineHandler()

    @app.get("/")
    def health_check():
        return {"Hello": "World"}

    @app.post("/start_pipeline")
    def start_pipeline(cfg : dict) -> str:
        return pipeline_handler.start_pipeline(cfg)

    @app.delete("/stop_pipeline")
    def stop_pipeline():
        return pipeline_handler.stop_pipeline()

    @app.get("/pipeline_state")
    def get_pipeline_state():
        return pipeline_handler.get_pipeline_state()
    return app


if __name__ == "__main__":
    uvicorn.run("neural_network_pipeline:create_app", host="0.0.0.0", port=8000, reload=False)