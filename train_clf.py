import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import model_clf as clasificador
import torchvision
import torchvision.transforms as transforms
import numpy as np

def entrenar(model, data, epochs, batch_size, lr, device,seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    loader=DataLoader(data, batch_size=batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()
    perdida_promedio = []
    for i in range(epochs):
        perdida =0
        for batch_idx, (data, target) in enumerate(loader):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            perdida += loss.item()

        promedio = perdida / len(loader)
        perdida_promedio.append(promedio)
        print(f"Época [{i + 1}/{epochs}]")
    return perdida_promedio


if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # Normalizado que se le hace al mnist
    ])

    train_dataset = torchvision.datasets.MNIST(
        root='./data',
        train=True,
        download=False,
        transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data',
        train=False,
        download=False,
        transform=transform
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=clasificador.CNN().to(device)
    epochs = 10
    batch_size = 64
    lr = 0.001
    seed=0
    perdida_prom=entrenar(model, train_dataset, epochs, batch_size, lr, device,seed)
    torch.save(model.state_dict(), './modelos/clasificador.pt')
    plt.figure()
    plt.plot(range(1, epochs + 1), perdida_prom, marker="o")
    plt.xlabel("Épocas")
    plt.ylabel("Pérdida")
    plt.title("Curva de Pérdida promedio en el clasificador")
    plt.grid(True)
    plt.savefig("./modelos/curva_perdida_clasificador.png")
    plt.close()