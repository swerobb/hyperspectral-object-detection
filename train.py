import argparse
import torch
from torch.utils.data import DataLoader

from hyperspectral_detector.model import create_model
from hyperspectral_detector.data_loader import create_dataset
from hyperspectral_detector.config import MODEL_PATH
dataset = create_dataset("train")


def collate_fn(batch):
    return tuple(zip(*batch))


loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_fn
)

print("Training images:", len(dataset))
print("Training batches:", len(loader))

model = create_model()
model.train()

#optimizer
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.005,
    momentum=0.9,
    weight_decay=0.0005
)

parser = argparse.ArgumentParser()

parser.add_argument("--epochs", type=int, default=1)
parser.add_argument("--max-batches", type=int, default=None)

args = parser.parse_args()

num_epochs = args.epochs
max_batches = args.max_batches


for epoch in range(num_epochs):
    for batch_index, (images, targets) in enumerate(loader):
        optimizer.zero_grad()
        loss_dict = model(list(images), list(targets))
        loss = sum(loss_dict.values())
        loss.backward()
        optimizer.step()

        print("Epoch:", epoch + 1)
        print("Batch:", batch_index + 1)
        print("Loss:", loss.item())

        if max_batches is not None and batch_index + 1 >= max_batches:
            break


torch.save(model.state_dict(), MODEL_PATH)

print("Model saved successfully")