import torch
from torch.utils.data import DataLoader
from dataset import RoadDataset
from torchvision.models.detection import ssdlite320_mobilenet_v3_large

TRAIN_IMG = r"C:\Users\JJVEERA\PycharmProjects\Road_Damage_2\roaddamage\train"
TRAIN_JSON = r"C:\Users\JJVEERA\PycharmProjects\Road_Damage_2\roaddamage\train.json"

VAL_IMG = r"C:\Users\JJVEERA\PycharmProjects\Road_Damage_2\roaddamage\val"
VAL_JSON = r"C:\Users\JJVEERA\PycharmProjects\Road_Damage_2\roaddamage\val.json"

train_data = RoadDataset(TRAIN_IMG, TRAIN_JSON)
val_data   = RoadDataset(VAL_IMG, VAL_JSON)

train_loader = DataLoader(
    train_data,
    batch_size=2,
    shuffle=True,
    collate_fn=lambda x: tuple(zip(*x))
)

model = ssdlite320_mobilenet_v3_large(weights="DEFAULT")
model.head.classification_head.num_classes = 2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

for epoch in range(5):
    model.train()
    total_loss = 0

    for imgs,targets in train_loader:
        imgs=[img.to(device) for img in imgs]
        targets=[{k:v.to(device) for k,v in t.items()} for t in targets]

        loss_dict=model(imgs,targets)
        loss=sum(loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss+=loss.item()

    print(f"Epoch {epoch+1} Loss:{total_loss:.4f}")

torch.save(model.state_dict(),"damage_model.pth")
print("Training Finished")
